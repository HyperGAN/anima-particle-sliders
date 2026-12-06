"""The ordinary Studio path pins the native recipe that trained the selected v2 RAWs."""
from importlib.metadata import version
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import load_file

from lumen_studio.comparison import V2
from lumen_studio.paired_profile import DEFAULT_FORMULATION, LEGACY_FORMULATION, study_formulation
from lumen_studio.study.training import arm_path, train
from lumen_studio_scoped.training import Checkpoint, _read_full, equal_state
from test_explicit_scoped import cache_fixture, runtime_fixture


def test_cycle28_wheel_extra_matches_the_runtime_lock():
    from packaging.requirements import Requirement

    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    pins = [line for line in (root / "configs/anima/requirements-cycle28.lock").read_text().splitlines()
            if line and not line.startswith("#")]
    assert project["optional-dependencies"]["cycle28"] == pins
    common, = [Requirement(dep) for dep in project["dependencies"] if Requirement(dep).name == "particle-sliders-core"]
    assert common.url is None and "0.16.0" in common.specifier


def test_binding_cannot_change_existing_study(tmp_path, monkeypatch):
    monkeypatch.delenv("ANIMA_TRAINING_FORMULATION", raising=False)
    assert study_formulation(tmp_path) == DEFAULT_FORMULATION
    monkeypatch.setenv("ANIMA_TRAINING_FORMULATION", LEGACY_FORMULATION)
    with pytest.raises(ValueError, match="differs from the existing study"):
        study_formulation(tmp_path)
    monkeypatch.setenv("ANIMA_TRAINING_FORMULATION", "typo")
    with pytest.raises(ValueError, match="Unknown"):
        study_formulation(tmp_path / "unused")


@pytest.mark.parametrize("old_source", ["data-config.json", "rates/rate/cursor.json", "fork"])
def test_markerless_studies_keep_native_field(tmp_path, old_source, monkeypatch):
    monkeypatch.delenv("ANIMA_TRAINING_FORMULATION", raising=False)
    if old_source != "fork":
        evidence = tmp_path / old_source
        evidence.parent.mkdir(parents=True, exist_ok=True)
        evidence.write_text("{}")
    assert study_formulation(tmp_path, fork=old_source == "fork") == LEGACY_FORMULATION


def test_normal_fit_resume_matches_native_control(tmp_path, monkeypatch):
    """Continue a markerless old cursor, or compare implicit v2 with the deployed explicit path."""
    release = version("particlegan")
    if release not in ("0.16.0", "0.16.2"):
        pytest.skip("Requires an admitted native trainer")
    legacy = release == "0.16.0"
    if legacy:
        monkeypatch.setenv("ANIMA_TRAINING_FORMULATION", LEGACY_FORMULATION)
    else:
        monkeypatch.delenv("ANIMA_TRAINING_FORMULATION", raising=False)
    outputs = SimpleNamespace(root=tmp_path / "ordinary", runtime=runtime_fixture())
    cache = cache_fixture(tmp_path / "cache", outputs.runtime)
    rates = dict(g=.00075, d=.009, particle=.03)

    def fit(out, steps, **kwargs):
        train(out, cache, {}, rates, steps, "fit", schedule_horizon=4, preview=lambda *_: [], **kwargs)
        arm = arm_path(out.root, rates)
        cursor = json.loads((arm / "cursor.json").read_text())
        return _read_full(Checkpoint(**cursor["full"])), load_file(cursor["raw"]["path"])

    monkeypatch.setenv("ANIMA_PAIRED_RECIPE", str(tmp_path / "explicit-comparison-only.json"))
    fit(outputs, 1)
    if legacy:
        (outputs.root / "training-formulation.json").unlink()
        monkeypatch.delenv("ANIMA_TRAINING_FORMULATION")
    ordinary, raw = fit(outputs, 2)
    assert study_formulation(outputs.root) == (LEGACY_FORMULATION if legacy else DEFAULT_FORMULATION)
    options = ordinary["options"]
    if legacy:
        assert "architecture" not in options and options["critic_width"] == 32
        monkeypatch.setenv("ANIMA_TRAINING_FORMULATION", LEGACY_FORMULATION)
    else:
        assert options["geometry"] == dict(rank=16, particles=256, branch_width=96, critic_width=128,
            hidden_layers=2, per_position=True, critic="paired-form-mlp", condition="target-neutral",
            spectral_norm=True)
        assert options["sigma"] == .15 and options["response_scale"] == 1 and options["ema_decay"] is None
    monkeypatch.delenv("ANIMA_PAIRED_RECIPE")
    control, direct_raw = fit(SimpleNamespace(root=tmp_path / "reference", runtime=runtime_fixture()), 2,
                              **({} if legacy else dict(architecture=V2)))
    assert equal_state(raw, direct_raw)
    for key in ("options", "sources", "cohort_id", "initialization", "game"):
        assert equal_state(ordinary[key], control[key]), key
    monkeypatch.setenv("ANIMA_TRAINING_FORMULATION", DEFAULT_FORMULATION if legacy else LEGACY_FORMULATION)
    with pytest.raises(ValueError, match="differs from the existing study"):
        fit(outputs, 2)


@pytest.mark.parametrize("formulation,comparison,paired", [
    (DEFAULT_FORMULATION, None, True),
    (LEGACY_FORMULATION, None, False),
    (None, "gmix-base", True),
])
def test_runtime_admits_bound_studio_cohort(tmp_path, monkeypatch, formulation, comparison, paired):
    import torch
    from lumen_studio import core_source, model_profiles

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research/post-training"))
    import campaign
    monkeypatch.delenv("ANIMA_TRAINING_FORMULATION", raising=False)
    if comparison:
        monkeypatch.setenv("ANIMA_COMPARISON_ARCHITECTURE", comparison)
    else:
        monkeypatch.delenv("ANIMA_COMPARISON_ARCHITECTURE", raising=False)
    calls = []
    monkeypatch.setattr(core_source, "verify_comparison_core", lambda: calls.append("comparison-core"))
    monkeypatch.setattr(core_source, "verify_core", lambda: calls.append("native-field-core"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=48 * 2**30))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda _: None)
    monkeypatch.setattr(model_profiles, "load_runtime", lambda *_a, **_k: calls.append("runtime"))
    campaign.open_runtime(training_formulation=formulation)
    assert calls == ["comparison-core" if paired else "native-field-core", "runtime"]

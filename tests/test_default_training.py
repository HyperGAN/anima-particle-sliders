"""The ordinary Studio path pins the native recipe that trained the selected v2 RAWs."""
from importlib.metadata import distribution
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hypergan import backend
from safetensors.torch import load_file

from lumen_studio.comparison import V2
from lumen_studio.core_source import COMMIT
from lumen_studio.joint_critic import JOINT, JOINT2, NativeJointCritic, joint2_geometry, joint_geometry
from lumen_studio.paired_profile import (
    CYCLE28_FORMULATION, DEFAULT_FORMULATION, JOINT_1600_FORMULATION, LEGACY_FORMULATION, study_formulation,
)
from lumen_studio.study.training import arm_path, train
from lumen_studio_scoped import open_inference, open_training
from lumen_studio_scoped.training import Checkpoint, _read_full, equal_state
from test_explicit_scoped import cache_fixture, runtime_fixture


@pytest.mark.parametrize("cohort", ["joint", "cycle28"])
def test_wheel_extra_matches_the_runtime_lock(cohort):
    from packaging.requirements import Requirement

    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    pins = [line for line in (root / f"configs/anima/requirements-{cohort}.lock").read_text().splitlines()
            if line and not line.startswith("#")]
    assert project["optional-dependencies"][cohort] == pins
    common, = [Requirement(dep) for dep in project["dependencies"] if Requirement(dep).name == "particle-sliders-core"]
    assert common.url == f"git+https://github.com/HyperGAN/particle-sliders.git@{COMMIT}#subdirectory=packages/particle-sliders-core"


def test_archived_softmin_joint_critic_scores_each_native_triplet_once():
    source = json.loads(distribution("particle-sliders-core").read_text("direct_url.json") or "{}")
    if source.get("vcs_info", {}).get("commit_id") != COMMIT:
        pytest.skip("Requires the joint core")
    critic = NativeJointCritic(channels=2, response_scale=2.0)
    target = torch.arange(8.0).reshape(1, 2, 2, 2)
    neutral = target.flip(-1) + 7
    residual = torch.full_like(target, 0.25, requires_grad=True)
    condition = torch.cat((target.flatten(1), neutral.flatten(1)), dim=1)
    calls = []
    handle = critic.joint.enc.register_forward_hook(lambda _, args, out: calls.append((args[0], out)))
    try:
        result = critic(residual, condition)
    finally:
        handle.remove()
    (triplet, logits), = calls
    torch.testing.assert_close(triplet, torch.cat((target + 2 * residual, target, neutral), dim=1).movedim(1, -1))
    scores = logits.flatten(1)
    expected = (torch.softmax(-scores / 0.5, dim=1) * scores).sum(1)
    torch.testing.assert_close(result, expected)
    (gradient,) = torch.autograd.grad(result.sum(), residual)
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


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


def test_joint2_rejects_previous_recipe_before_opening_the_runtime(tmp_path):
    destination = tmp_path / "wrong-recipe"
    with pytest.raises(ValueError, match="unsupported Anima training preset"):
        open_training(None, None, destination, "finalform", mode="fresh", cohort_id="test",
                      architecture=JOINT2, sigma=.15, preset="unified_v20")
    assert not destination.exists()


@pytest.mark.parametrize("selected", [DEFAULT_FORMULATION, JOINT_1600_FORMULATION, CYCLE28_FORMULATION,
                                      LEGACY_FORMULATION])
def test_normal_fit_resume_matches_native_control(tmp_path, monkeypatch, selected):
    """Resume each installed cohort and compare it to two uninterrupted updates."""
    if backend.version() != "0.19.0":
        pytest.skip("Requires an admitted native trainer")
    legacy = selected == LEGACY_FORMULATION
    joint2 = selected == DEFAULT_FORMULATION
    joint = joint2 or selected == JOINT_1600_FORMULATION
    if joint2:
        monkeypatch.delenv("ANIMA_TRAINING_FORMULATION", raising=False)
    else:
        monkeypatch.setenv("ANIMA_TRAINING_FORMULATION", selected)
    outputs = SimpleNamespace(root=tmp_path / "ordinary", runtime=runtime_fixture())
    cache = cache_fixture(tmp_path / "cache", outputs.runtime)
    rates = dict(g=.00075, d=.009, particle=.03)

    def fit(out, steps, **kwargs):
        train(out, cache, {}, rates, steps, "fit", schedule_horizon=4, preview=lambda *_: [], **kwargs)
        arm = arm_path(out.root, rates)
        cursor = json.loads((arm / "cursor.json").read_text())
        inference = open_inference(out.runtime, "finalform", raw=Checkpoint(**cursor["raw"]))
        try:
            assert inference.native_metadata["step"] == steps
        finally:
            inference.close()
        full = _read_full(Checkpoint(**cursor["full"]))
        raw = Path(cursor["raw"]["path"])
        sidecar = json.loads(raw.with_suffix(".scoped.json").read_text())
        assert full["options"] == sidecar["options"]
        assert full["sources"] == sidecar["sources"]
        return full, load_file(raw)

    monkeypatch.setenv("ANIMA_PAIRED_RECIPE", str(tmp_path / "explicit-comparison-only.json"))
    fit(outputs, 1)
    if legacy:
        (outputs.root / "training-formulation.json").unlink()
        monkeypatch.delenv("ANIMA_TRAINING_FORMULATION")
    ordinary, raw = fit(outputs, 2)
    assert study_formulation(outputs.root) == selected
    options = ordinary["options"]
    if legacy:
        assert "architecture" not in options and options["critic_width"] == 32
        monkeypatch.setenv("ANIMA_TRAINING_FORMULATION", LEGACY_FORMULATION)
    elif joint2:
        assert options["architecture"] == JOINT2
        assert options["geometry"] == joint2_geometry()
        assert options["preset"] == options["geometry"]["preset"] == "unified_v21"
        game = ordinary["game"]["config"]
        assert game["boundary_mode"] == "strict"
        assert game["pg_version"] == ordinary["sources"]["joint_core"]["particlegan"] == "0.19.0"
        assert game["pg_source_profile"] == "release-0.19.0"
        assert game["recipe"]["optimizer_family"] == "unified_v21_equil"
        assert game["recipe"]["prior_regularizer"] == "unified_v21"
        assert options["geometry"]["formulation"] == "particle-joint2-r16-v1"
        assert options["sigma"] == .15 and options["response_scale"] == 1 and options["ema_decay"] is None
        assert ordinary["sources"]["joint_core"]["core"] == COMMIT
        assert ordinary["game"]["config"]["formulation"] == joint2_geometry()
    elif joint:
        assert options["architecture"] == JOINT
        assert options["geometry"] == dict(rank=16, particles=256, branch_width=96, **joint_geometry())
        assert options["sigma"] == .15 and options["response_scale"] == 1 and options["ema_decay"] is None
        assert ordinary["sources"]["joint_core"]["core"] == COMMIT
    else:
        assert options["geometry"] == dict(rank=16, particles=256, branch_width=96, critic_width=128,
            hidden_layers=2, per_position=True, critic="paired-form-mlp", condition="target-neutral",
            spectral_norm=True)
        assert options["sigma"] == .15 and options["response_scale"] == 1 and options["ema_decay"] is None
    monkeypatch.delenv("ANIMA_PAIRED_RECIPE")
    control, direct_raw = fit(SimpleNamespace(root=tmp_path / "reference", runtime=runtime_fixture()), 2,
                              **({} if legacy or joint else dict(architecture=V2)))
    assert equal_state(raw, direct_raw)
    for key in ("options", "sources", "cohort_id", "initialization", "game"):
        assert equal_state(ordinary[key], control[key]), key
    monkeypatch.setenv("ANIMA_TRAINING_FORMULATION", DEFAULT_FORMULATION if legacy else LEGACY_FORMULATION)
    with pytest.raises(ValueError, match="differs from the existing study"):
        fit(outputs, 2)


@pytest.mark.parametrize("formulation,comparison,expected", [
    (DEFAULT_FORMULATION, None, "joint-core"),
    (JOINT_1600_FORMULATION, None, "joint-core"),
    (CYCLE28_FORMULATION, None, "comparison-core"),
    (LEGACY_FORMULATION, None, "native-field-core"),
    (None, "gmix-base", "comparison-core"),
])
def test_runtime_admits_bound_studio_cohort(tmp_path, monkeypatch, formulation, comparison, expected):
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
    monkeypatch.setattr(core_source, "verify_joint_core", lambda: calls.append("joint-core"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=48 * 2**30))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda _: None)
    monkeypatch.setattr(model_profiles, "load_runtime", lambda *_a, **_k: calls.append("runtime"))
    campaign.open_runtime(training_formulation=formulation)
    assert calls == [expected, "runtime"]

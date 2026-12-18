"""CPU checks for the Anima samplers on the shared particle-sliders core (no torch)."""
import json
from pathlib import Path
import tomllib
import warnings

import pytest

pytest.importorskip("safetensors")
pytest.importorskip("numpy")
pytest.importorskip("particle_slider_merging.union")
sampling = pytest.importorskip("particle_sliders.sampling")

from anima_sampler_fakes import ROOT, anima_record, fake, write_slider  # noqa: E402
from anima_particle_sliders import header  # noqa: E402
from anima_particle_sliders.sampler import (  # noqa: E402
    SAMPLERS, AnimaGmixSampler, AnimaNonTurboSampler, AnimaSampler, for_base)
from particle_sliders.calibration import UncalibratedWarning  # noqa: E402
from particle_sliders.sampling import RequestError, Runner, registry  # noqa: E402

SITE_MODELS = ("anima-2b", "anima-2b-non-turbo", "anima-2b-gmix", "anima-2b-v2", "anima-2b-paired-candidate")


@pytest.fixture(autouse=True)
def quiet_uncalibrated():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UncalibratedWarning)
        yield


def request(*sliders, model="anima-2b", seed=7, **kw):
    return {"schema": "particle-slider-sample-v1", "model": model, "prompt": "a fox in snow",
            "seed": seed, "sliders": [{"ref": str(p), "strength": s} for p, s in sliders], **kw}


def rendered(receipt):
    return json.loads(Path(receipt["output"]).read_text())


def test_every_site_anima_model_has_an_entry_point():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    points = project["entry-points"]["particle_sliders.samplers"]
    assert set(points) == set(SITE_MODELS)
    classes = {cls.__name__: cls for cls in SAMPLERS}
    for model, target in points.items():
        module, _, name = target.partition(":")
        assert module == "anima_particle_sliders.sampler"
        assert classes[name].info.model == model
    # Every alias is unique, so registry alias lookup is unambiguous.
    aliases = [a for cls in SAMPLERS for a in (cls.info.model, *cls.info.aliases)]
    assert len(aliases) == len(set(aliases))
    assert "anima_particle_sliders*" in (ROOT / "pyproject.toml").read_text()


@pytest.mark.parametrize("cls", SAMPLERS)
def test_registry_opens_and_describes_without_loading(cls, monkeypatch):
    monkeypatch.setattr(registry, "_extra", {cls.info.model: cls})
    sampler = registry.open_sampler(cls.info.model)
    described = sampler.info.to_json()
    assert sampler._runtime is None  # construction is cheap
    assert described["comfyui"] == "plugin" and described["merge_modes"] == ["exact"]
    assert described["composition"] == "rack" and described["outputs"] == ["png", "webp"]
    assert described["links"]["code"].startswith("https://github.com/HyperGAN/anima-particle-sliders")
    assert {"code", "docs", "comfyui"} <= set(described["links"])
    assert any("strength x alpha" in note for note in described["notes"])
    assert sampler.calibrate is True
    assert registry.open_sampler(cls.info.aliases[0]).info.model == cls.info.model


def test_core_pin_is_the_shared_sampler_core():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    core = [d for d in project["dependencies"] if d.startswith("particle-sliders-core")]
    assert core and "@105b6804fede1de032405f68797e7abe87a173d8#" in core[0]


def test_sliders_recorded_under_the_previous_core_lock_still_load():
    from lumen_studio.contracts import file_hash
    from lumen_studio.provenance import checkpoint_identity_accepted

    current = dict(model=header.TURBO_MODEL, sha256="0" * 64, identity_schema="portable-model-v1",
                   environment_sha256=file_hash(ROOT / "configs/anima/requirements.lock"), runtime_sha256="2" * 64)
    for previous in ("c7bb48cf06df34518b06d1f4f1924db4c352712d37b5a54c2bc91d82b0f68534",  # core d19d5736
                     "73c26ba9f76a9d5e2bd04b5fd2294bae29ecf0e1df1bb3f6e45c04013a1e3892"):
        assert checkpoint_identity_accepted(dict(current, environment_sha256=previous), current)
    assert not checkpoint_identity_accepted(dict(current, environment_sha256="f" * 64), current)
    assert not checkpoint_identity_accepted(dict(current, environment_sha256=previous, runtime_sha256="9" * 64),
                                           current)


def test_header_accepts_joint2_and_returns_its_cohort(tmp_path):
    path = write_slider(tmp_path / "a.safetensors")
    cohort = AnimaSampler().validate_adapter(path, "anima-2b")
    assert cohort["model"] == "anima-2b" and cohort["format"] == header.JOINT2_FORMAT
    assert cohort["base_model"] == header.TURBO_MODEL
    other = write_slider(tmp_path / "b.safetensors", 2.0, step=900)
    assert AnimaSampler().validate_adapter(other, "anima-2b") == cohort  # same cohort, other weights


@pytest.mark.parametrize("change, message", [
    (dict(model=header.REGULAR_MODEL), "was made for"),
    (dict(fmt="anima-turbo-something-else-v9"), "does not load"),
    (dict(architecture_override={"rank": 8}), "shared-net architecture"),
    (dict(depth=27), "native order"),
])
def test_header_refuses_foreign_adapters(tmp_path, change, message):
    change = dict(change)
    override = change.pop("architecture_override", None)
    path = write_slider(tmp_path / "x.safetensors", **change)
    if override is not None:
        record = anima_record()
        record["architecture"] = dict(record["architecture"], **override)
        _rewrite(path, record)
    with pytest.raises(header.AdapterError, match=message):
        AnimaSampler().validate_adapter(path, "anima-2b")


def _rewrite(path, record):
    import numpy as np
    from safetensors.numpy import save_file
    save_file({"particles": np.zeros((2, 4), dtype=np.float32)}, str(path),
              metadata={"anima": json.dumps(record)})


def test_header_refuses_files_without_an_anima_record(tmp_path):
    import numpy as np
    from safetensors.numpy import save_file
    plain = tmp_path / "lora.safetensors"
    save_file({"w": np.zeros(2, dtype=np.float32)}, str(plain))
    with pytest.raises(header.AdapterError, match="no Anima slider record"):
        AnimaSampler().validate_adapter(plain, "anima-2b")
    junk = tmp_path / "junk.safetensors"
    junk.write_bytes(b"\x01\x00")
    with pytest.raises(header.AdapterError):
        AnimaSampler().validate_adapter(junk, "anima-2b")


def test_non_turbo_checks_its_own_base_and_depth(tmp_path):
    path = write_slider(tmp_path / "nt.safetensors", model=header.REGULAR_MODEL, depth=4)
    assert AnimaNonTurboSampler().validate_adapter(path, "anima-2b-non-turbo")["base_model"] == header.REGULAR_MODEL
    with pytest.raises(header.AdapterError):
        AnimaSampler().validate_adapter(path, "anima-2b")
    assert for_base(header.REGULAR_MODEL) is AnimaNonTurboSampler and for_base(header.TURBO_MODEL) is AnimaSampler


def test_render_hands_each_leaf_dose_to_the_native_mixer(tmp_path):
    a = write_slider(tmp_path / "a.safetensors", 1.0, alpha=2.5)  # calibrated
    b = write_slider(tmp_path / "b.safetensors", 2.0)  # legacy: alpha 1.0
    sampler = fake(AnimaSampler)()
    runner = Runner(sampler, output_dir=tmp_path / "out")
    receipt = runner.sample(request((a, 0.4), (b, -1.5), options={"width": 768, "height": 512}))
    image = rendered(receipt)
    doses = {leaf["sha256"]: leaf["dose"] for leaf in receipt["rack"]}
    assert image["doses"] == doses
    assert sorted(doses.values()) == [-1.5, 1.0]  # 0.4 x 2.5 and -1.5 x 1.0
    assert image["format"] == "PNG" and receipt["width"] == 768 and receipt["steps"] == 10
    assert receipt["load_seconds"] >= 0
    native = sampler._runtime.renders[-1]
    assert (native["width"], native["height"], native["seed"]) == (768, 512, 7)


def test_strength_zero_is_the_base_and_sliders_are_cached(tmp_path):
    a = write_slider(tmp_path / "a.safetensors")
    sampler = fake(AnimaSampler)()
    runner = Runner(sampler, output_dir=tmp_path / "out")
    base = rendered(runner.sample(request(seed=3)))
    zero = rendered(runner.sample(request((a, 0.0), seed=3, output=str(tmp_path / "zero.png"))))
    assert base == zero and base["doses"] == {}
    runner.sample(request((a, 1.0), seed=4))
    runner.sample(request((a, 0.5), seed=5))
    assert sampler.loads == ["a.safetensors"]  # lazy, then resident
    assert sampler.evict(next(iter(sampler._resident))) and not sampler._resident


def test_exact_merge_of_two_joint2_sliders_renders_like_its_rack(tmp_path):
    a = write_slider(tmp_path / "a.safetensors", 1.0, alpha=2.0)
    b = write_slider(tmp_path / "b.safetensors", 3.0)
    sampler = fake(AnimaSampler)()
    runner = Runner(sampler, output_dir=tmp_path / "out")
    merged = runner.merge([f"{a}:0.5", f"{b}:-2"], output=str(tmp_path / "merged.safetensors"))
    assert merged["mode"] == "exact" and merged["leaf_count"] == 2
    from particle_slider_merging.union import read_manifest
    manifest = read_manifest(tmp_path / "merged.safetensors", model="anima-2b")
    assert manifest["cohort"]["format"] == header.JOINT2_FORMAT
    rack = runner.sample(request((a, 0.5), (b, -2), seed=9))
    union = runner.sample(request((tmp_path / "merged.safetensors", 1.0), seed=9,
                                  output=str(tmp_path / "union.png")))
    assert len(union["rack"]) == 2  # the union expands back into its two leaves
    assert rendered(union)["doses"] == rendered(rack)["doses"]
    assert sorted(leaf["dose"] for leaf in union["rack"]) == [-2.0, 1.0]
    half = runner.sample(request((tmp_path / "merged.safetensors", 0.5), seed=9,
                                 output=str(tmp_path / "half.png")))
    assert sorted(rendered(half)["doses"].values()) == [-1.0, 0.5]


def test_exact_merge_refuses_mixed_cohorts(tmp_path):
    joint2 = write_slider(tmp_path / "j.safetensors")
    routed = write_slider(tmp_path / "r.safetensors", fmt=header.ROUTED_FORMAT)
    runner = Runner(fake(AnimaSampler)(), output_dir=tmp_path / "out")
    with pytest.raises(ValueError, match="cohorts differ"):
        runner.merge([f"{joint2}:1", f"{routed}:1"], output=str(tmp_path / "m.safetensors"))
    foreign = write_slider(tmp_path / "nt.safetensors", model=header.REGULAR_MODEL, depth=4)
    with pytest.raises(ValueError):
        runner.merge([f"{joint2}:1", f"{foreign}:1"], output=str(tmp_path / "n.safetensors"))


def test_arms_never_share_a_union(tmp_path):
    a = write_slider(tmp_path / "a.safetensors")
    b = write_slider(tmp_path / "b.safetensors", 2.0)
    gmix = Runner(fake(AnimaGmixSampler)(), output_dir=tmp_path / "gmix")
    gmix.merge([f"{a}:1", f"{b}:1"], output=str(tmp_path / "g.safetensors"))
    turbo = Runner(fake(AnimaSampler)(), output_dir=tmp_path / "turbo")
    with pytest.raises(ValueError):
        turbo.sample(request((tmp_path / "g.safetensors", 1.0)))


def test_routed_only_rack_needs_a_fitted_merge(tmp_path):
    r1 = write_slider(tmp_path / "r1.safetensors", fmt=header.ROUTED_FORMAT)
    r2 = write_slider(tmp_path / "r2.safetensors", 2.0, fmt=header.ROUTED_FORMAT)
    j = write_slider(tmp_path / "j.safetensors")
    runner = Runner(fake(AnimaSampler)(), output_dir=tmp_path / "out")
    runner.sample(request((r1, 1.0)))
    runner.sample(request((r1, 1.0), (j, 1.0), seed=8))
    with pytest.raises(RequestError, match="fitted merge"):
        runner.sample(request((r1, 1.0), (r2, 1.0), seed=9))
    arm = Runner(fake(AnimaGmixSampler)(), output_dir=tmp_path / "arm")
    arm.sample(request((r1, 1.0), (r2, 1.0), model="anima-2b-gmix", seed=9))  # site renders arms directly
    n1, n2 = (write_slider(tmp_path / f"n{i}.safetensors", float(i), fmt=header.ROUTED_FORMAT,
                           model=header.REGULAR_MODEL, depth=4) for i in (1, 2))
    base = Runner(fake(AnimaNonTurboSampler)(), output_dir=tmp_path / "nt")
    base.sample(request((n1, 1.0), (n2, 1.0), model="anima-2b-non-turbo", seed=9))  # direct rack on the site


def test_request_checks(tmp_path):
    a = write_slider(tmp_path / "a.safetensors")
    runner = Runner(fake(AnimaSampler)(), output_dir=tmp_path / "out")
    with pytest.raises(RequestError, match="negative prompt"):
        runner.sample(request((a, 1.0), negative_prompt="blurry"))
    with pytest.raises(RequestError, match="multiple of 16"):
        runner.sample(request(options={"width": 500}))
    with pytest.raises(RequestError, match="no option"):
        runner.sample(request(options={"cfg": 3}))
    foreign = write_slider(tmp_path / "nt.safetensors", model=header.REGULAR_MODEL, depth=4)
    with pytest.raises(RequestError, match="was made for"):
        runner.sample(request((foreign, 1.0)))
    webp = runner.sample(request(options={"format": "webp"}))
    assert webp["output"].endswith(".webp") and rendered(webp)["format"] == "WEBP"


def test_non_turbo_defaults_to_its_profile_steps(tmp_path):
    a = write_slider(tmp_path / "nt.safetensors", model=header.REGULAR_MODEL, depth=4)
    sampler = fake(AnimaNonTurboSampler)()
    receipt = Runner(sampler, output_dir=tmp_path / "out").sample(request((a, 1.0), model="anima-2b-non-turbo"))
    assert sampler._runtime.renders[-1]["steps"] is None  # RegularRuntime fills its locked profile
    assert receipt["base_model"] == header.REGULAR_MODEL


def test_unload_closes_the_runtime(tmp_path):
    sampler = fake(AnimaSampler)()
    runtime = sampler.warm()
    sampler.unload()
    sampler.unload()  # safe twice
    assert runtime.closed and sampler._runtime is None and not sampler.health()["loaded"]

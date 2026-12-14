"""Keep the measured box tied to the exact prepared model and teacher layout."""
import json
from pathlib import Path

from lumen_studio.contracts import digest, file_hash
from lumen_studio.model_profiles import TURBO


def test_modal_box_matches_the_current_portable_turbo_conversion():
    config = Path(__file__).resolve().parents[1] / "configs/anima"
    catalog = json.loads((config / "modal-boxes.json").read_text())
    assert catalog["schema"] == "particle-slider-modal-boxes-v1"
    profile = catalog["profiles"]["anima-2b"]

    # The portable index replaces all model installation paths with $MODEL_ROOT.
    # Check the recorded index digest against the published identity before
    # rebinding the conversion to this checkout's requirements.lock.
    locked = json.loads((config / "converted-model.lock.json").read_text())
    locked["files"]["modular_model_index.json"] = "9dab2db226f6c38cc46fa36fa97f24f3fc0e38c51d15cfb0e6fceec63b5dbf3d"
    published = json.loads((config / "released-identity.json").read_text())
    assert digest(locked) == published["sha256"]
    locked["environment_sha256"] = file_hash(config / "requirements.lock")
    assert profile["workload"] == dict(
        checkpoint_sha256=digest(locked), trainer="anima-turbo-whole-scene", formulation="joint2",
        sampling_steps=TURBO.steps, cfg=TURBO.cfg, teacher_scenes=1,
        size=512, batch_size=2, precision="bf16", updates=32,
    )
    assert profile["box"] == dict(gpu="A10", cpu=1, memory=3072)


def test_regular_box_matches_official_base_and_full_native_replay():
    from dataclasses import asdict
    from lumen_studio.model_profiles import REGULAR_MODEL, non_turbo

    config = Path(__file__).resolve().parents[1] / "configs/anima"
    catalog = json.loads((config / "modal-boxes.json").read_text())
    model = "anima-2b-non-turbo"
    profile = catalog["profiles"][model]
    work, box = profile["workload"], profile["box"]
    expected = json.loads((config / "modal-regular-base.lock.json").read_text())
    pins = json.loads((config / "model.lock.json").read_text())
    assert expected["model"] == REGULAR_MODEL
    assert expected["source"] == dict(
        repo=pins["tokenizer_repo"], revision=pins["tokenizer_revision"], transformer_sha256=None,
    )
    assert len(expected["files"]) == 15
    assert work["checkpoint_sha256"] == digest(expected)
    assert work["model_revision"] == pins["tokenizer_revision"]
    assert work["formulation"] == "joint2" and work["checkpointing"] is True
    assert (work["size"], work["updates"], work["batch_size"]) == (512, 24, 2)
    sample = work["sampling"]
    native = asdict(non_turbo())
    assert {k: sample[k] for k in native} == native == expected["sampling"]
    assert work["sampling_steps"] == sample["steps"] == 35
    assert sample["adapter"] == "particle" and sample["strength"] == 1
    assert sample["pairs"] == 2 and sample["unloaded_controls"] == 1
    assert box == dict(gpu="A10", cpu=1, memory=3072)
    proof = profile["measurement"]
    assert proof["profile_sha256"] == digest(dict(model=model, box=box, workload=work))
    assert proof["app_usd"] > 0
    assert proof["backprop_timer"] == "phase"
    assert proof["worker_hour_usd"] == 1.0613
    first = proof["first_update_seconds"] + proof["app_setup_seconds"]
    assert abs(first - proof["launcher_to_first_seconds"]) < .003
    assert set(proof["phases"]) == {"setup", "training", "control", "attached"}
    assert all(p["seconds"] > 0 and p["device_peak_mib"] > 0 for p in proof["phases"].values())
    evidence = profile["evidence"]
    assert evidence["neutral_checks"] == 1
    assert evidence["positive"] == evidence["attached_samples"] == 2
    replay = sum(proof["phases"][arm]["seconds"] for arm in ("control", "attached"))
    total = (proof["backprop_seconds"] + replay) * proof["worker_hour_usd"] / 3600
    assert abs(total - evidence["fit_replay_worker_usd"]) < 1e-6
    assert 0 < total <= proof["app_usd"]


def test_modal_turbo_comparisons_keep_distinct_geometry_and_replay():
    from lumen_studio.comparison import ARCHITECTURES, BASE, V2
    from lumen_studio.paired_profile import options

    root = Path(__file__).resolve().parents[1]
    config = root / "configs/anima"
    profiles = json.loads((config / "modal-boxes.json").read_text())["profiles"]
    panel = json.loads((config / "modal-comparison-panel.json").read_text())
    challenger = json.loads((root / "research/paired-transfer/challenger.json").read_text())
    locked = json.loads((config / "converted-model.lock.json").read_text())
    locked["files"]["modular_model_index.json"] = "9dab2db226f6c38cc46fa36fa97f24f3fc0e38c51d15cfb0e6fceec63b5dbf3d"
    # These exact measurements came from the pinned pilot runtime.
    locked["environment_sha256"] = "c869521a3a4d1064346a16844c68dd973cbae045e2f68c34cfc23a79c2bffd0c"
    for model, architecture, selection in (
        ("anima-2b-gmix", BASE, {}),
        ("anima-2b-v2", V2, options()),
        ("anima-2b-paired-candidate", V2, options(challenger)),
    ):
        profile = profiles[model]
        job, box, proof = (profile[k] for k in ("workload", "box", "measurement"))
        geometry = ARCHITECTURES[architecture]
        assert job["checkpoint_sha256"] == digest(locked)
        assert job["environment_sha256"] == locked["environment_sha256"]
        assert job["runtime_sha256"] == "a0a4da4bc592bce9a7f1d13cd09a17bc28dbd31bb374e78fa87a143129374a5b"
        assert job["model_revision"] == locked["revision"]
        assert job["panel_sha256"] == digest(panel)
        assert job["architecture"] == architecture
        assert (job["rank"], job["particles"]) == (geometry.rank, geometry.particles)
        assert job["critic_width"] == selection.get("pair_width", geometry.critic_width)
        assert job["sigma"] == selection.get("sigma", 1.)
        assert job["paired_spectral_norm"] == selection.get("paired_spectral_norm")
        if model.endswith("candidate"):
            assert job["recipe_sha256"] == digest(challenger)
        else:
            assert "recipe_sha256" not in job
        assert job["size"] == 512 and job["updates"] == 32 and job["batch_size"] == 2
        assert job["teacher_points"] == 2 * TURBO.steps
        assert job["sampling_steps"] == job["sampling"]["steps"] == TURBO.steps
        assert job["sampling"]["adapter"] == "particle"
        assert job["sampling"]["pairs"] == len(panel["held"]) == 3
        assert job["sampling"]["strength"] == 1.0
        assert job["sampling"]["unloaded_controls"] == 1
        assert box == dict(gpu="A10", cpu=1, memory=3072)
        assert proof["profile_sha256"] == digest(dict(model=model, box=box, workload=job))
        assert proof["app_usd"] > 0 and len(bytes.fromhex(proof["adapter_sha256"])) == 32
        assert proof["backprop_timer"] == "phase"
        assert proof["worker_hour_usd"] == 1.0613
        first = proof["first_update_seconds"] + proof["app_setup_seconds"]
        assert abs(first - proof["launcher_to_first_seconds"]) < .003
        assert set(proof["phases"]) == {"setup", "training", "control", "attached"}
        assert all(p["seconds"] > 0 and p["device_peak_mib"] > 0 for p in proof["phases"].values())
        assert sum(p["seconds"] for p in proof["phases"].values()) <= proof["worker_seconds"] + .01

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
    assert set(proof["phases"]) == {"setup", "training", "control", "attached"}
    assert all(p["seconds"] > 0 and p["device_peak_mib"] > 0 for p in proof["phases"].values())

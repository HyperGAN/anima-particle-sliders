"""Model verification uses committed conversion pins, independently of a host lock."""
import json

import pytest

from lumen_studio import prepare, provenance
from lumen_studio.contracts import atomic_json, digest, file_hash
from lumen_studio.study.scene_prompts import TRAINING_STYLE_FILE


@pytest.fixture
def conversion(tmp_path, monkeypatch):
    config = tmp_path / "configs/anima"
    config.mkdir(parents=True)
    (config / "requirements.lock").write_bytes(b"current")
    atomic_json(config / "hypergan-replay.json", {"prior_environments": {"previous": "previous-core"}})
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    root = tmp_path / "local"
    root.mkdir()
    index = "modular_model_index.json"
    model = "transformer/model.safetensors"
    (root / "transformer").mkdir()
    (root / model).write_bytes(b"pinned model")
    (root / TRAINING_STYLE_FILE).write_bytes(b"local style")
    portable = {"components": [{"pretrained_model_name_or_path": "$MODEL_ROOT"}]}
    lock = dict(model="Turbo", revision="pinned", environment_sha256="original", defaults={"cfg": 1},
                files={index: digest(portable), model: file_hash(root / model)})
    for subdir in ("tokenizer", "t5_tokenizer"):
        name = subdir + "/tokenizer_config.json"
        (root / subdir).mkdir()
        (root / name).write_text('{"local_files_only": false, "extra_ids": 100}')
        lock["files"][name] = file_hash(root / name)
    atomic_json(config / "released-identity.json", {"sha256": digest(lock)})
    lock["files"][index] = "original-index-sha"
    atomic_json(config / "converted-model.lock.json", lock)
    portable["components"][0]["pretrained_model_name_or_path"] = str(root)
    atomic_json(root / index, portable)
    lock["files"][index] = file_hash(root / index)
    atomic_json(root / "anima-lock.json", lock)
    monkeypatch.setattr(provenance, "model_identity",
                        lambda path: json.loads((path / "anima-lock.json").read_bytes()))
    return root, lock


@pytest.mark.parametrize("stamp", ["current", "original", "previous"])
def test_verifies_relocated_conversion_and_retains_local_stamp(conversion, stamp):
    root, lock = conversion
    if stamp == "current":
        stamp = file_hash(root.parent / "configs/anima/requirements.lock")
    lock["environment_sha256"] = stamp
    atomic_json(root / "anima-lock.json", lock)
    assert prepare.verify_prepared_turbo(root) == lock


@pytest.mark.parametrize("variation", ["offline", "mixed", "modified"])
def test_only_exact_offline_tokenizer_pair_is_accepted(conversion, variation):
    root, lock = conversion
    for subdir in ("tokenizer", "t5_tokenizer"):
        name = subdir + "/tokenizer_config.json"
        path = root / name
        data = path.read_text().replace("false", "true")
        if variation == "modified":
            data = data.replace("100", "101")
        path.write_text(data)
        lock["files"][name] = file_hash(path)
        if variation == "mixed":
            break
    atomic_json(root / "anima-lock.json", lock)
    if variation == "offline":
        assert prepare.verify_prepared_turbo(root) == lock
    else:
        with pytest.raises(ValueError):
            prepare.verify_prepared_turbo(root)


@pytest.mark.parametrize("damage", [
    "omitted", "missing", "replaced", "rewritten", "env", "revision",
    "external", "altered", "extra", "symlink", "traversal", "type", "oversized",
])
def test_reject_changed_model_even_when_locally_rehashed(conversion, damage):
    root, lock = conversion
    name = "transformer/model.safetensors"
    weights = root / name
    index = "modular_model_index.json"
    if damage == "omitted":
        del lock["files"][name]
    elif damage == "missing":
        weights.unlink()
    elif damage in ("replaced", "rewritten"):
        weights.write_bytes(b"other")
        if damage == "rewritten":
            lock["files"][name] = file_hash(weights)
    elif damage == "env":
        lock["environment_sha256"] = "unrelated"
    elif damage == "revision":
        lock["revision"] = "other"
    elif damage == "type":
        lock["defaults"]["cfg"] = True
    elif damage == "oversized":
        lock["revision"] = "x" * (4 << 20)
    elif damage in ("external", "altered"):
        component = {"pretrained_model_name_or_path": str(root)}
        if damage == "external":
            component["pretrained_model_name_or_path"] = str(root.parent)
        else:
            component["extra"] = True
        atomic_json(root / index, {"components": [component]})
        lock["files"][index] = file_hash(root / index)
    elif damage == "extra":
        (root / "transformer/model.safetensors.index.json").write_bytes(b"{}")
    elif damage == "symlink":
        weights.rename(root.parent / "outside")
        weights.symlink_to(root.parent / "outside")
    elif damage == "traversal":
        lock["files"]["../outside"] = "never-read"
    atomic_json(root / "anima-lock.json", lock)
    with pytest.raises(ValueError):
        prepare.verify_prepared_turbo(root)

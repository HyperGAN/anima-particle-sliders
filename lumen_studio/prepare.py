"""Pinned official conversion; does not use or mutate Music Studio environments."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

from .contracts import atomic_json, digest, file_hash
from .study.scene_prompts import TRAINING_STYLE_FILE

ROOT = Path(__file__).resolve().parents[1]


def _read_metadata(path):
    with path.open("rb") as stream:
        data = stream.read((4 << 20) + 1)
    if len(data) > 4 << 20:
        raise ValueError("Turbo metadata exceeds 4 MiB")
    return data


def _offline_tokenizers(root, files):
    """Recognize the exact pair saved by Transformers under HF_HUB_OFFLINE.

    Require both files to reproduce their published bytes after changing only
    this one flag. Never rewrite the local files or their training identity.
    """
    flag = b'"local_files_only": true'
    updates = {}
    for name in ("tokenizer/tokenizer_config.json", "t5_tokenizer/tokenizer_config.json"):
        raw = _read_metadata(root / name)
        if raw.count(flag) != 1:
            return {}
        original = raw.replace(flag, b'"local_files_only": false')
        if hashlib.sha256(original).hexdigest() != files[name]:
            return {}
        updates[name] = hashlib.sha256(raw).hexdigest()
    return updates


def verify_prepared_turbo(directory):
    """Check a local Turbo conversion against the product pins without loading a model.

    The install path and conversion environment may differ from the release.
    Check both explicitly and keep the local identity for training and replay.
    """
    from .provenance import model_identity

    config = ROOT / "configs/anima"
    trusted = json.loads((config / "converted-model.lock.json").read_bytes())
    released = json.loads((config / "released-identity.json").read_bytes())
    root = Path(directory).resolve(strict=True)
    names = set(trusted["files"]) | {"anima-lock.json"}
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("Expected regular files in the Turbo conversion")
        if path.is_file() and path.relative_to(root).as_posix() not in names | {TRAINING_STYLE_FILE}:
            raise ValueError("Unexpected file in the Turbo conversion")
    if not all((root / name).is_file() for name in names):
        raise ValueError("Incomplete Turbo conversion")

    def local_component(obj):
        key = "pretrained_model_name_or_path"
        if key in obj:
            if obj[key] != str(root):
                raise ValueError("Turbo component points outside the model directory")
            obj[key] = "$MODEL_ROOT"
        return obj

    index = "modular_model_index.json"
    index_bytes = _read_metadata(root / index)
    trusted["files"][index] = digest(json.loads(index_bytes, object_hook=local_component))
    if digest(trusted) != released["sha256"]:
        raise ValueError("Turbo pipeline differs from the released conversion")
    trusted["files"][index] = hashlib.sha256(index_bytes).hexdigest()
    trusted["files"].update(_offline_tokenizers(root, trusted["files"]))
    local = json.loads(_read_metadata(root / "anima-lock.json"))
    # A verified conversion retains its own stamp. The active training
    # environment is independently bound by model_identity below.
    prior = json.loads((config / "hypergan-replay.json").read_bytes())["prior_environments"]
    stamps = (trusted["environment_sha256"], file_hash(config / "requirements.lock"), *prior)
    if digest(local) not in {digest(dict(trusted, environment_sha256=stamp)) for stamp in stamps}:
        raise ValueError("Turbo manifest differs from the pinned conversion")
    for name, expected in trusted["files"].items():
        if file_hash(root / name) != expected:
            raise ValueError(f"Turbo file hash mismatch: {name}")
    return model_identity(root)


def pinned_converters(converter, lock):
    converter.mkdir(parents=True, exist_ok=True)
    for name, expected in lock["converter"].items():
        path = converter / name
        if not path.exists():
            url = f"https://raw.githubusercontent.com/huggingface/diffusers/{lock['diffusers_revision']}/scripts/{name}"
            path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
        if file_hash(path) != expected:
            raise ValueError(f"Converter checksum mismatch: {name}")


def convert(output):
    from huggingface_hub import hf_hub_download, snapshot_download
    lock = json.loads((ROOT / "configs/anima/model.lock.json").read_text())
    output = Path(output).resolve()
    if (output / "anima-lock.json").exists():
        if json.loads((output / "anima-lock.json").read_text())["model"] != lock["model"]:
            raise ValueError("Choose a new model directory for Turbo")
        return output
    converter = output.parent / "converter"
    pinned_converters(converter, lock)
    weights = {}
    for name, expected in lock["source_files"].items():
        path = hf_hub_download(lock["repo"], name, revision=lock["revision"])
        if file_hash(path) != expected:
            raise ValueError(f"Weight checksum mismatch: {name}")
        weights[Path(name).name] = path
    tokenizers = Path(snapshot_download(lock["tokenizer_repo"], revision=lock["tokenizer_revision"],
                                        allow_patterns=["tokenizer/*", "t5_tokenizer/*"]))
    # The official Turbo file has Comfy's wrapper prefix, unlike the Base file
    # used by the upstream converter. Strip exactly that prefix, with collision
    # and mixed-layout checks; the upstream tensor conversion remains unmodified.
    from safetensors.torch import load_file, save_file
    state = load_file(weights["anima-turbo-v1.1.safetensors"], device="cpu")
    prefix = "model.diffusion_model."
    if any(k.startswith(prefix) for k in state):
        if not all(k.startswith(prefix) for k in state):
            raise ValueError("Unexpected mixed transformer key prefixes")
        normalized = converter / "turbo-unprefixed.safetensors"
        save_file({"net." + k[len(prefix):]: v for k, v in state.items()}, str(normalized))
        weights["anima-turbo-v1.1.safetensors"] = str(normalized)
        lock["prefix_normalization"] = dict(removed=prefix, replacement="net.", sha256=file_hash(normalized))
    del state
    command = [sys.executable, str(converter / "convert_anima_to_diffusers.py"),
        "--transformer_ckpt_path", weights["anima-turbo-v1.1.safetensors"],
        "--text_encoder_ckpt_path", weights["qwen_3_06b_base.safetensors"],
        "--vae_ckpt_path", weights["qwen_image_vae.safetensors"],
        "--qwen_tokenizer_path", str(tokenizers / "tokenizer"),
        "--t5_tokenizer_path", str(tokenizers / "t5_tokenizer"),
        "--output_path", str(output), "--save_pipeline", "--dtype", "bf16"]
    subprocess.run(command, check=True)
    lock["environment_sha256"] = file_hash(ROOT / "configs/anima/requirements.lock")
    lock["files"] = {str(p.relative_to(output)): file_hash(p)
                     for p in sorted(output.rglob("*"))
                     if p.is_file() and p.name not in ("anima-lock.json", TRAINING_STYLE_FILE)}
    atomic_json(output / "anima-lock.json", lock)
    return output

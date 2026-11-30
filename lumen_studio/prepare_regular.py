"""Prepare the official regular pipeline or replace its DiT and text conditioner."""
from dataclasses import asdict
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .contracts import atomic_json, file_hash
from .model_profiles import REGULAR_MODEL
from .prepare import ROOT, pinned_converters


def native_weights(state):
    """Accept uniform native, Diffusers-converter, or Comfy DiT key prefixes."""
    prefix = next((p for p in ("model.diffusion_model.", "net.") if any(k.startswith(p) for k in state)), "")
    if not all(key.startswith(prefix) for key in state):
        raise ValueError("Unexpected mixed transformer key prefixes")
    normalized = {"net." + k.removeprefix(prefix): v for k, v in state.items()}
    blocks = {int(m[1]) for key in normalized if (m := re.match(r"net\.blocks\.(\d+)\.", key))}
    if not blocks or blocks != set(range(max(blocks) + 1)):
        raise ValueError("Expected contiguous native Anima transformer blocks starting at zero")
    return normalized, len(blocks)


def convert_transformer(converter, checkpoint, destination):
    # Run in a dedicated interpreter. The pinned upstream converter strictly
    # checks every tensor against the configured architecture before saving.
    sys.path.insert(0, str(converter))
    from convert_anima_to_diffusers import convert_text_conditioner, split_anima_transformer_checkpoint
    from convert_cosmos_to_diffusers import TRANSFORMER_CONFIGS, convert_transformer as convert
    from safetensors.torch import load_file
    import torch

    native, depth = native_weights(load_file(checkpoint))
    transformer, conditioner = split_anima_transformer_checkpoint(native)
    architecture = "Cosmos-2.0-Diffusion-2B-Text2Image"
    TRANSFORMER_CONFIGS[architecture] = dict(TRANSFORMER_CONFIGS[architecture], num_layers=depth)
    convert(architecture, state_dict=transformer).to(torch.bfloat16).save_pretrained(destination / "transformer")
    convert_text_conditioner(conditioner).to(torch.bfloat16).save_pretrained(destination / "text_conditioner")


def prepare_regular(output, checkpoint, sampling):
    from huggingface_hub import snapshot_download

    output = Path(output).resolve()
    pins = json.loads((ROOT / "configs/anima/model.lock.json").read_text())
    source = dict(repo=pins["tokenizer_repo"], revision=pins["tokenizer_revision"],
                  transformer_sha256=file_hash(checkpoint) if checkpoint else None)
    requested = dict(model=REGULAR_MODEL, source=source, sampling=asdict(sampling))
    if output.exists():
        lock_path = output / "anima-lock.json"
        existing = json.loads(lock_path.read_text()) if lock_path.is_file() else {}
        if all(existing.get(k) == v for k, v in requested.items()):
            return output
        raise ValueError("Choose a new model directory for a different checkpoint or sampling profile")

    components = ["scheduler", "tokenizer", "t5_tokenizer", "text_encoder", "vae"]
    if checkpoint is None:
        components.extend(["transformer", "text_conditioner"])
    index_name = "modular_model_index.json"
    snapshot = Path(snapshot_download(source["repo"], revision=source["revision"],
                                      allow_patterns=[index_name, *(f"{k}/*" for k in components)]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".anima-") as temporary:
        staged = Path(temporary) / "model"
        staged.mkdir()
        for component in components:
            shutil.copytree(snapshot / component, staged / component)
        if checkpoint:
            converter = Path(temporary) / "converter"
            pinned_converters(converter, pins)
            subprocess.run([sys.executable, "-m", "lumen_studio.prepare_regular", str(converter),
                            str(checkpoint), str(staged)], check=True)
            if file_hash(checkpoint) != source["transformer_sha256"]:
                raise ValueError("Checkpoint changed during conversion")
        index = json.loads((snapshot / index_name).read_text())
        for component in index.values():
            if isinstance(component, list):
                component[2]["pretrained_model_name_or_path"] = str(output)
        atomic_json(staged / index_name, index)
        lock = dict(requested, files={str(p.relative_to(staged)): file_hash(p)
                                      for p in sorted(staged.rglob("*")) if p.is_file()})
        atomic_json(staged / "anima-lock.json", lock)
        staged.rename(output)
    return output


if __name__ == "__main__":
    convert_transformer(*(Path(arg) for arg in sys.argv[1:]))

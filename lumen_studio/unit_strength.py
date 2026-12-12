"""Calibrate a Joint2 inference copy without changing its training checkpoint."""
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from safetensors import safe_open

from .alpha_adapter import write_alpha_export
from .checkpoint_validation import validated_tensor_state
from .contracts import file_hash
from .particles import JOINT2_ARCHITECTURE, JOINT2_FORMAT, ParticleAdapter


def _validate_joint2(metadata, state):
    if (not isinstance(metadata, dict) or metadata.get("format") != JOINT2_FORMAT
            or metadata.get("architecture") != JOINT2_ARCHITECTURE or metadata.get("weights") != "live"
            or type(metadata.get("step")) is not int or metadata["step"] <= 0):
        raise ValueError("Expected a trained live Joint2 checkpoint")
    if "inference_export" in metadata:
        raise ValueError("Joint2 inference exports already include their native strength")
    if (not isinstance(metadata.get("model_identity"), dict) or not metadata["model_identity"]
            or not metadata.get("normalization")
            or not isinstance(metadata.get("manifest_sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", metadata["manifest_sha256"])):
        raise ValueError("Missing Joint2 checkpoint provenance")
    names = metadata.get("targets")
    if (not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names)
            or len(set(names)) != len(names)):
        raise ValueError("Invalid Joint2 targets")

    # Rebuild the expected tensor schema without loading the diffusion model.
    # This checks the shared net, bank, routers and every branch before scaling.
    with torch.device("meta"):
        targets = {}
        for i, name in enumerate(names):
            down = state.get(f"branches.{i}.down.weight")
            up = state.get(f"branches.{i}.up.weight")
            if (down is None or up is None or down.ndim != 2 or up.ndim != 2
                    or down.shape[1] == 0 or up.shape[0] == 0):
                raise ValueError("Invalid Joint2 projection")
            targets[name] = torch.nn.Linear(down.shape[1], up.shape[0], bias=False)
        adapter = ParticleAdapter(SimpleNamespace(named_modules=targets.items), joint2=True)
    if adapter.names != names:
        raise ValueError("Invalid Joint2 targets")
    validated_tensor_state(state, adapter.state_dict())


def export_unit_strength(source: Path, output: Path, *, native_strength: float, source_sha256: str) -> str:
    """Write an immutable inference file with strength 1 at the caller's selected gain.

    The caller verifies the study result and supplies the matching RAW digest.
    Keep that original RAW for training, replay and ordinary LoRA distillation.
    """
    if type(native_strength) not in (int, float) or not 0 < native_strength <= 5:
        raise ValueError("Expected a native strength above zero and at most five")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Bind the hash and the tensor read to a single private snapshot.
    with TemporaryDirectory(dir=output.parent) as scratch:
        snapshot = Path(scratch) / "raw.safetensors"
        shutil.copyfile(source, snapshot)
        if file_hash(snapshot) != source_sha256:
            raise ValueError("Joint2 source checkpoint digest mismatch")
        with safe_open(str(snapshot), framework="pt", device="cpu") as handle:
            metadata = json.loads((handle.metadata() or {}).get("anima", "{}"))
            state = {key: handle.get_tensor(key) for key in handle.keys()}
        _validate_joint2(metadata, state)
        for i in range(len(metadata["targets"])):
            # Only the bias-free output projection is linear in the edit.
            # The branch already applies its native alpha/rank factor.
            key = f"branches.{i}.up.weight"
            state[key] = state[key] * float(native_strength)
            if not torch.isfinite(state[key]).all():
                raise ValueError("Native strength overflowed a Joint2 output projection")
        metadata["inference_export"] = dict(schema="anima-unit-strength-v1",
                                            source_checkpoint_sha256=source_sha256,
                                            native_strength=float(native_strength))
        return write_alpha_export(state, metadata, output)

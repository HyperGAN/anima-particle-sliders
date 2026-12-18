"""Patch a ComfyUI Anima ``MODEL`` with a resolved core rack (``Sampler.comfy_attach``).

Modelled on sliders.ntcai.xyz's ``integrations/comfyui_particle_sliders/plora.py``:
each slider loads through ``particle_io.ParticleNetwork.load`` (every tensor is
read before this returns, so union leaves in a temporary directory are safe),
Diffusers target names map to ComfyUI's projections, and a clone-local model
function wrapper attaches the Studio routed Mixer for each call only. Chained
attaches combine into one rack (repeated sliders add their doses), and the
original model is never modified.

For the guided non-Turbo profile, sliders act on the conditional half of the
batch only, as in ``comfy_particle.ParticleWrapper`` and the house runtime.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import sys

from particle_sliders.sampling import RequestError


@dataclass(frozen=True)
class Entry:
    digest: str
    network: object
    strength: float
    joint2: bool


def _load(transformer, path, digest, strength, base_model):
    from particle_io import ParticleNetwork, comfy_name
    from safetensors import SafetensorError

    from .header import JOINT2_FORMAT

    try:
        network, metadata = ParticleNetwork.load(str(path), block_count=len(transformer.blocks))
    except (KeyError, TypeError, ValueError, RuntimeError, SafetensorError) as exc:
        raise RequestError(f"Expected a native Anima pLoRA: {exc}") from exc
    if metadata["model_identity"]["model"] != base_model:
        raise RequestError(f"This slider was made for {metadata['model_identity']['model']!r}, not {base_model!r}")
    network.names = [comfy_name(name) for name in network.names]
    modules = dict(transformer.named_modules())
    for name, branch in zip(network.names, network.branches, strict=True):
        module = modules.get(name)
        down = branch.blocks[0].down if hasattr(branch, "blocks") else branch.down
        if module is None or (module.out_features, module.in_features) != (branch.up.out_features, down.in_features):
            raise RequestError(f"Anima projection {name} does not match this pLoRA")
    return Entry(digest, network, strength, metadata["format"] == JOINT2_FORMAT)


class AnimaRack:
    """One wrapper per clone. Never round each slider separately into the model dtype."""

    def __init__(self, transformer, entries, previous, *, conditional_only=False, routed_rack_needs_merge=True):
        from comfy_particle import model_lock

        self.transformer = transformer
        self.entries = entries
        self.previous = previous
        self.conditional_only = conditional_only
        self.routed_rack_needs_merge = routed_rack_needs_merge
        self.lock = model_lock(transformer)
        self.norms = [module for name, module in transformer.named_modules()
                      if name.startswith("blocks.") and name.endswith((".q_norm", ".k_norm"))]

    @contextmanager
    def _studio_attention(self):
        # Studio's pinned Diffusers attention uses RMSNorm eps=1e-5; ComfyUI's
        # 1e-6 over-amplifies the small keys joint2 adds to padded text tokens.
        saved = [(norm, norm.eps) for norm in self.norms]
        try:
            for norm, _ in saved:
                norm.eps = 1e-5
            yield
        finally:
            for norm, eps in saved:
                norm.eps = eps

    def _move(self, device):
        import torch

        if not isinstance(device, torch.dtype):
            for entry in self.entries.values():
                if entry.network.particles.device != device:
                    entry.network.to(device=device, dtype=torch.float32)

    def to(self, device):
        if sys.is_finalizing():  # ModelPatcher.__del__ can run after torch unloads
            return self
        with self.lock:
            self._move(device)
            if hasattr(self.previous, "to"):
                self.previous.to(device)
        return self

    def models(self):
        return self.previous.models() if hasattr(self.previous, "models") else []

    def cleanup(self):
        if hasattr(self.previous, "cleanup"):
            self.previous.cleanup()

    def _call(self, model_function, arguments):
        if self.previous is not None:
            return self.previous(model_function, arguments)
        return model_function(arguments["input"], arguments["timestep"], **arguments["c"])

    def _mask(self, arguments):
        """None: every row is conditional. False: none is. Else a row mask."""
        import torch

        groups = arguments.get("cond_or_uncond")
        batch = arguments["input"].shape[0]
        if not groups or batch % len(groups) or any(g not in (0, 1) for g in groups):
            raise RequestError("Invalid ComfyUI guidance batch")
        if all(groups):
            return False
        if not any(groups):
            return None
        return torch.tensor(groups, device=arguments["input"].device).eq(0).repeat_interleave(batch // len(groups))

    def __call__(self, model_function, arguments):
        if (self.routed_rack_needs_merge and len(self.entries) > 1
                and not any(entry.joint2 for entry in self.entries.values())):
            raise RequestError("Mixing only older routed Anima adapters requires a fitted merge in Studio")
        mask = self._mask(arguments) if self.conditional_only else None
        if mask is False:
            return self._call(model_function, arguments)
        with self.lock:
            self._move(arguments["input"].device)
            if mask is None:
                return self._mixed(model_function, arguments)
            return self._masked(model_function, arguments, mask)

    def _mixed(self, model_function, arguments):
        from lumen_studio.particles import Mixer

        mixer = Mixer(self.transformer)
        try:
            for key, entry in self.entries.items():
                mixer.add(key, entry.network)
            strengths = {key: entry.strength for key, entry in self.entries.items()}
            with self._studio_attention(), mixer.scales(strengths):
                return self._call(model_function, arguments)
        finally:
            mixer.close()

    def _masked(self, model_function, arguments, mask):
        # The routed Mixer's sum (sorted names, one dtype cast), on conditional rows only.
        modules = dict(self.transformer.named_modules())
        keys = sorted(self.entries)
        names = self.entries[keys[0]].network.names
        handles = []

        def hook_for(index):
            def hook(module, args, output):
                delta = None
                for key in keys:
                    entry = self.entries[key]
                    part = entry.network.branches[index](args[0], entry.network.particles) * entry.strength
                    delta = part if delta is None else delta + part
                delta = delta * mask.reshape(len(mask), *([1] * (delta.ndim - 1)))
                return output + delta.to(output.dtype)
            return hook

        try:
            for index, name in enumerate(names):
                handles.append(modules[name].register_forward_hook(hook_for(index)))
            with self._studio_attention():
                return self._call(model_function, arguments)
        finally:
            for handle in handles:
                handle.remove()


def attach(model_patcher, rack, *, base_model, conditional_only=False, routed_rack_needs_merge=True):
    """Return a clone of ``model_patcher`` with ``rack`` (core RackLeaf values) attached."""
    transformer = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
    if type(transformer).__name__ != "Anima":
        raise RequestError("Connect an Anima diffusion MODEL to apply Anima sliders")
    previous = model_patcher.model_options.get("model_function_wrapper")
    entries = {}
    if isinstance(previous, AnimaRack):
        entries = dict(previous.entries)
        previous = previous.previous
    for leaf in rack:
        if leaf.dose == 0:
            continue
        old = entries.pop(leaf.sha256, None)
        if old is not None:
            combined = old.strength + leaf.dose
            if combined:
                entries[leaf.sha256] = replace(old, strength=combined)
            continue
        entry = _load(transformer, leaf.path, leaf.sha256, leaf.dose, base_model)
        if entries and entry.network.names != next(iter(entries.values())).network.names:
            raise RequestError("Anima slider targets do not agree")
        entries[leaf.sha256] = entry
    clone = model_patcher.clone()
    if entries:
        clone.set_model_unet_function_wrapper(AnimaRack(
            transformer, entries, previous, conditional_only=conditional_only,
            routed_rack_needs_merge=routed_rack_needs_merge))
    elif previous is not None:
        clone.set_model_unet_function_wrapper(previous)
    else:
        clone.model_options.pop("model_function_wrapper", None)
    return clone

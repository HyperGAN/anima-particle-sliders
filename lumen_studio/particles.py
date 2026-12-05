"""Independent routed rank-8 branches, summed on the same linear input."""
import json
from pathlib import Path
from functools import partial

import torch
from torch import nn
from safetensors.torch import load_file, save_file

from particle_sliders import winning_formulation
from particle_sliders.routed_mixer import Branch, Mixer as RoutedMixer

from .comparison import ARCHITECTURES, V2, WinnerBranch
from .contracts import canonical, digest, file_hash, normalized_strengths
from .checkpoint_validation import validated_tensor_state

FORMAT = "anima-turbo-routed-particles-v1"
ARCHITECTURE = dict(rank=8, particles=128, particle_dim=4, router_width=16, branch_width=48,
                    targets=["to_q", "to_k", "to_v", "to_out.0"])
V2_FORMAT = "anima-turbo-dperpos-particles-v1"
_winner = ARCHITECTURES[V2]
V2_ARCHITECTURE = dict(ARCHITECTURE, rank=_winner.rank, particles=_winner.particles,
                       branch_width=_winner.branch_width, alpha=8)
STABILIZED_FORMAT = "anima-turbo-cycle28-normalized-router-alpha16-v1"
STABILIZED_ARCHITECTURE = dict(V2_ARCHITECTURE, alpha=16, router_input_norm="layernorm-no-affine")
SCALE_FORMAT = "anima-turbo-cycle28-alpha16-v1"
ROUTER_FORMAT = "anima-turbo-cycle28-normalized-router-alpha8-v1"
SEQUENCE_FORMAT = "anima-turbo-cycle28-sequence-mean-router-v1"
POSITION_FORMAT = "anima-turbo-cycle28-position-sequence-router-v1"
GENERATOR_FORMATS = {"baseline":V2_FORMAT, "stabilized":STABILIZED_FORMAT,
                     "scale":SCALE_FORMAT, "router":ROUTER_FORMAT, "sequence":SEQUENCE_FORMAT, "pos-seq":POSITION_FORMAT}
GENERATOR_GEOMETRY = {V2_FORMAT:V2_ARCHITECTURE, STABILIZED_FORMAT:STABILIZED_ARCHITECTURE,
                      SCALE_FORMAT:dict(V2_ARCHITECTURE, alpha=16),
                      ROUTER_FORMAT:dict(V2_ARCHITECTURE, router_input_norm="layernorm-no-affine"),
                      SEQUENCE_FORMAT:dict(V2_ARCHITECTURE, router_sequence_mean=True),
                      POSITION_FORMAT:dict(V2_ARCHITECTURE, router_sequence_mean=True, position_code="fourier-index-4")}
_STAMP = winning_formulation()
_SPEC = _STAMP.spec
if (ARCHITECTURE["rank"] != _SPEC["adapter_rank"] or ARCHITECTURE["particles"] != _SPEC["parts"]
        or ARCHITECTURE["particle_dim"] != _SPEC["particle_dim"]
        or ARCHITECTURE["router_width"] != _SPEC["router_width"]
        or ARCHITECTURE["branch_width"] != _SPEC["adapter_width"]):
    raise RuntimeError("Anima export architecture drifted from the gmix stamp")


class ParticleAdapter(nn.Module):
    def __init__(self, transformer, *, winner=False, stabilized=False, generator_variant="baseline"):
        super().__init__()
        self.architecture = V2_ARCHITECTURE if winner else ARCHITECTURE
        self.format = V2_FORMAT if winner else FORMAT
        branch = WinnerBranch if winner else Branch
        if stabilized:
            generator_variant = "stabilized"
        if generator_variant != "baseline":
            if not winner or generator_variant not in GENERATOR_FORMATS:
                raise ValueError("Unknown cycle28 generator geometry")
            self.format = GENERATOR_FORMATS[generator_variant]
            self.architecture = GENERATOR_GEOMETRY[self.format]
            branch = partial(WinnerBranch, alpha=self.architecture["alpha"],
                             normalize_router="router_input_norm" in self.architecture,
                             sequence_mean=self.architecture.get("router_sequence_mean",False),
                             position_code="position_code" in self.architecture)
        self.particles = nn.Parameter(torch.randn(self.architecture["particles"], self.architecture["particle_dim"]))
        self.names = [name for name, mod in transformer.named_modules()
                      if isinstance(mod, nn.Linear) and any(name.endswith(t) for t in ARCHITECTURE["targets"])]
        if not self.names:
            raise ValueError("No Anima attention targets found")
        modules = dict(transformer.named_modules())
        self.branches = nn.ModuleList([branch(modules[n].in_features, modules[n].out_features) for n in self.names])

    @classmethod
    def for_export(cls, transformer, path):
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            meta = json.loads(handle.metadata()["anima"])
        for variant, tag in GENERATOR_FORMATS.items():
            if tag == meta["format"]:
                return cls(transformer, winner=True, generator_variant=variant)
        return cls(transformer)

    def export(self, path, *, model_identity, normalization, manifest_hash, step, ema=None):
        if not model_identity or not normalization or len(manifest_hash) != 64:
            raise ValueError("Native exports require model, normalization and manifest provenance")
        metadata = dict(format=self.format, architecture=self.architecture, targets=self.names,
                        model_identity=model_identity, normalization=normalization,
                        manifest_sha256=manifest_hash, step=step, weights="ema" if ema is not None else "live")
        state = self.state_dict() if ema is None else ema
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError("Exports are immutable; use a new checkpoint path")
        tmp = path.with_suffix(".tmp")
        save_file({k: v.detach().cpu().contiguous() for k, v in state.items()}, str(tmp),
                  metadata={"anima": canonical(metadata)})
        tmp.replace(path)
        return file_hash(path)

    def load_export(self, path, *, model_identity):
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = json.loads(f.metadata()["anima"])
        if meta["format"] != self.format or meta["architecture"] != self.architecture or meta["targets"] != self.names:
            raise ValueError("Incompatible particle architecture")
        from .provenance import checkpoint_identity_accepted
        if not checkpoint_identity_accepted(meta["model_identity"], model_identity):
            raise ValueError("Checkpoint belongs to a different model runtime")
        state = validated_tensor_state(load_file(str(path)), self.state_dict())
        self.load_state_dict(state, strict=True)
        return meta


class Mixer(RoutedMixer):
    def set_mix(self, mix, energy):
        strengths = normalized_strengths(mix, energy)
        if any(value and name not in self.adapters for name, value in strengths.items()):
            raise ValueError("Select a checkpoint for every active slider")
        self.strengths = strengths
        return strengths


def init_ema(adapter):
    return {k: v.detach().clone() for k, v in adapter.state_dict().items()}


@torch.no_grad()
def update_ema(ema, adapter):
    decay = float(winning_formulation().spec["ema"])
    for k, v in adapter.state_dict().items():
        ema[k].lerp_(v, 1. - decay)

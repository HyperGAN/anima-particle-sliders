"""One mixer channel for a set of independent, signed Joint2 generators."""

import json
import re

from safetensors import safe_open
from torch import nn

from .model_profiles import REGULAR_MODEL, TURBO_MODEL
from .particles import JOINT2_FORMAT

MODELS = {"anima-2b": TURBO_MODEL, "anima-2b-non-turbo": REGULAR_MODEL}


def canonical(model):
    model = "anima-2b" if model == "anima" else model
    if model not in MODELS:
        raise ValueError("Expected an Anima model")
    return model


def require_joint2(path):
    with safe_open(str(path), framework="pt", device="cpu") as archive:
        header = archive.metadata() or {}
    raw = json.loads(header.get("anima", "{}"))
    if ("particle_slider_union" in header or raw.get("format") != JOINT2_FORMAT
            or raw.get("weights") != "live"):
        raise ValueError("Select current Joint2 Anima sliders trained on the same model")


def cohort(model, network, identity):
    expected = MODELS[canonical(model)]
    if identity.get("model") != expected or not re.fullmatch("[0-9a-f]{64}", str(identity.get("sha256"))):
        raise ValueError("The adapter belongs to a different or unverified Anima base model")
    return dict(model=expected, sha256=identity["sha256"], targets=network.names,
                dimensions=[[b.down.in_features, b.up.out_features] for b in network.branches])


class _Projection:
    """The native mixer and ComfyUI pass the same hidden input to every source."""

    def __init__(self, members, index):
        self.parts = [(net.branches[index], net, weight) for net, weight in members]
        first = self.parts[0][0]
        self.down, self.up = first.down, first.up

    def __call__(self, hidden, particles):
        delta = None
        for branch, net, weight in self.parts:
            part = branch(hidden, net.particles) * weight
            delta = part if delta is None else delta + part
        return delta


class ExactAdapter(nn.Module):
    """Keep the full source modules registered and move them together on .to()."""

    particles = None  # Each projection uses its own original bank.

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList([net for net, _ in members])
        self.names = self.members[0].names
        self.branches = [_Projection(members, i) for i in range(len(self.names))]
        self.eval().requires_grad_(False)


def load_exact(path, load_member):
    from particle_slider_merging.union import open_union, read_manifest

    manifest = read_manifest(path)
    model = canonical(manifest["model"])
    members = []
    with open_union(path, model=model) as leaves:
        for source, weight in leaves:
            require_joint2(source)
            network, identity = load_member(source)
            if cohort(model, network, identity) != manifest["cohort"]:
                raise ValueError("Anima union model or projections differ")
            members.append((network, weight))
    adapter = ExactAdapter(members)
    return adapter, dict(format=manifest["schema"], model_identity=identity,
                         targets=adapter.names, blocks=len(members))

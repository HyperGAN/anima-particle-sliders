"""Exercise the public task, native mixer and Comfy reader on CPU."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from particle_slider_merging.task import merge
from particle_slider_merging.union import read_manifest

from lumen_studio.exact_merge import MODELS
from lumen_studio.merge_provider import merge as provider
from lumen_studio.particle_merge import load_for_runtime
from lumen_studio.particles import Mixer, ParticleAdapter
from lumen_studio.unit_strength import export_unit_strength
from particle_io import ParticleNetwork


def runtime_for(model, *, width=4, stamp="0"):
    # Full target names and depth for Turbo, small projection widths for CPU.
    count = 28 if model == "anima-2b" else 2
    host = nn.Module()
    host.transformer_blocks = nn.ModuleList()
    for _ in range(count):
        block = nn.Module()
        for label in ("attn1", "attn2"):
            layer = nn.Module()
            for name in ("to_q", "to_k", "to_v"):
                setattr(layer, name, nn.Linear(width, width))
            layer.to_out = nn.ModuleList([nn.Linear(width, width)])
            setattr(block, label, layer)
        host.transformer_blocks.append(block)
    identity = dict(model=MODELS[model], sha256=stamp * 64, identity_schema="portable-model-v1",
                    environment_sha256="1" * 64, runtime_sha256="2" * 64)
    return SimpleNamespace(transformer=host, device="cpu", identity=identity)


def export(runtime, path, *, joint2=True, gain=None):
    network = ParticleAdapter(runtime.transformer, joint2=joint2)
    with torch.no_grad():
        for branch in network.branches:
            branch.up.weight.normal_()
    raw = path if gain is None else path.with_suffix(".raw.safetensors")
    digest = network.export(raw, model_identity=runtime.identity, normalization={"cache_fingerprint": "f"},
                            manifest_hash="a" * 64, step=4)
    if gain is not None:
        export_unit_strength(raw, path, native_strength=gain, source_sha256=digest)
        raw.unlink()
    return path


@pytest.mark.parametrize("model", list(MODELS))
def test_nested_joint2_union_preserves_every_projection_and_unit_strength(tmp_path, model):
    torch.manual_seed(15)
    runtime = runtime_for(model)
    a = export(runtime, tmp_path / "a.safetensors", gain=1.75)
    b = export(runtime, tmp_path / "b.safetensors")
    first, saved = tmp_path / "first.safetensors", tmp_path / "saved.safetensors"
    merge(model, [(a, .5), (b, -1)], first, provider=provider)
    receipt = merge(model, [(first, -1.25), (a, .25)], saved, provider=provider)
    assert receipt["method"] == "exact_native_union"
    assert receipt["unique_files"] == 2 and receipt["leaf_count"] == 3
    assert [leaf["weight"] for leaf in read_manifest(saved)["leaves"]] == [-.625, 1.25, .25]
    sources = [load_for_runtime(runtime, path) for path in (a, b, a)]
    for path in (first, a, b):
        path.unlink()
    for restored in [load_for_runtime(runtime, saved), ParticleNetwork.load(saved)[0]]:
        mixer = Mixer(runtime.transformer)
        try:
            for name, source in zip("abc", sources):
                mixer.add(name, source)
            mixer.add("merged", restored.to("cpu"))
            hidden = torch.randn(2, 4)
            with torch.no_grad():
                for name in restored.names:
                    layer = runtime.transformer.get_submodule(name)
                    base = layer(hidden)
                    with mixer.scales({"a": -.625, "b": 1.25, "c": .25}):
                        direct = layer(hidden)
                    assert not torch.equal(base, direct)
                    with mixer.scales({"merged": 1}):
                        assert torch.equal(layer(hidden), direct)
                    with mixer.scales({"merged": -1}):
                        torch.testing.assert_close(layer(hidden) - base, base - direct)
                    with mixer.scales({"merged": 0}):
                        assert torch.equal(layer(hidden), base)
        finally:
            mixer.close()
    # An embedded leaf must still match the recorded digest.
    with saved.open("r+b") as fp:
        fp.seek(-1, 2)
        byte = fp.read(1)
        fp.seek(-1, 2)
        fp.write(bytes([byte[0] ^ 1]))
    with pytest.raises(ValueError, match="digest"):
        ParticleNetwork.load(saved)


@pytest.mark.parametrize("other, error", [
    ({"stamp": "a"}, "cohorts differ"), ({"width": 5}, "cohorts differ"),
    ({"model": "anima-2b"}, "different or unverified"), ({"joint2": False}, "current Joint2"),
])
def test_reject_incompatible_sources_without_writing(tmp_path, other, error):
    model = "anima-2b-non-turbo"
    first = export(runtime_for(model), tmp_path / "first.safetensors")
    other = dict(other)
    joint2 = other.pop("joint2", True)
    second = export(runtime_for(other.pop("model", model), **other), tmp_path / "other.safetensors", joint2=joint2)
    dest = tmp_path / "out.safetensors"
    with pytest.raises(ValueError, match=error):
        merge(model, [(first, 1), (second, -1)], dest, provider=provider)
    assert not dest.exists()

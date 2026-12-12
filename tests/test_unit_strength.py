"""The same native inference file should work in Studio and ComfyUI."""
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from comfy_particle import ParticleWrapper
from lumen_studio.alpha_adapter import read_metadata
from lumen_studio.contracts import canonical, file_hash
from lumen_studio.model_profiles import TURBO_MODEL
from lumen_studio.particle_merge import load_for_runtime
from lumen_studio.particles import Mixer, ParticleAdapter
from lumen_studio.unit_strength import export_unit_strength
from particle_io import ParticleNetwork, comfy_name


GAIN = 3.65625


def checkpoint(tmp_path, *, full=False):
    host = nn.Module()
    host.transformer_blocks = nn.ModuleList()
    for _ in range(28 if full else 1):
        block = nn.Module()
        for name in ("attn1", "attn2"):
            attention = nn.Module()
            attention.to_q, attention.to_k, attention.to_v = (nn.Linear(4, 4) for _ in range(3))
            attention.to_out = nn.Sequential(nn.Linear(4, 4))
            setattr(block, name, attention)
        host.transformer_blocks.append(block)
    adapter = ParticleAdapter(host, joint2=True)
    for branch in adapter.branches:
        nn.init.normal_(branch.up.weight, std=0.1)
    source = tmp_path / "raw.safetensors"
    identity = {"model": TURBO_MODEL}
    digest = adapter.export(source, model_identity=identity, normalization={"scale": 1},
                            manifest_hash="a" * 64, step=448)
    return source, digest, SimpleNamespace(transformer=host, identity=identity, device="cpu")


@torch.no_grad()
def test_studio_and_comfy_use_the_same_calibration(tmp_path):
    torch.manual_seed(71)
    raw, digest, runtime = checkpoint(tmp_path, full=True)
    output = tmp_path / "new" / "unit.safetensors"
    unit_digest = export_unit_strength(raw, output, native_strength=GAIN, source_sha256=digest)
    assert unit_digest == file_hash(output) != digest == file_hash(raw)
    repeat = tmp_path / "repeat.safetensors"
    assert export_unit_strength(raw, repeat, native_strength=GAIN, source_sha256=digest) == unit_digest

    original = load_for_runtime(runtime, raw)
    unit = load_for_runtime(runtime, output)
    network, metadata = ParticleNetwork.load(output, block_count=28)
    assert metadata == dict(read_metadata(raw), inference_export={
        "schema": "anima-unit-strength-v1", "native_strength": GAIN, "source_checkpoint_sha256": digest,
    })
    state = unit.state_dict()
    for name, value in original.state_dict().items():
        expected = value * GAIN if name.endswith(".up.weight") else value
        assert torch.equal(state[name], expected)

    x = torch.randn(2, 4)
    assert len(network.branches) == len(unit.branches) == len(original.branches) == 224
    for i, branch in enumerate(original.branches):
        expected = branch(x, original.particles) * GAIN
        torch.testing.assert_close(unit.branches[i](x, unit.particles), expected)
        torch.testing.assert_close(network.branches[i](x, network.particles), expected)

    modules = dict(runtime.transformer.named_modules())
    layer = modules[unit.names[0]]
    base = layer(x)
    delta = original.branches[0](x, original.particles) * GAIN
    assert not torch.equal(base, base + delta)

    class ComfyHost(nn.Module):
        def named_modules(self):
            return [(comfy_name(n), modules[n]) for n in network.names]

    host = ComfyHost()
    mixer = Mixer(runtime.transformer)
    mixer.add("unit", unit)
    try:
        for strength in (0., 0.5, 1.):
            with mixer.scales({"unit": strength}):
                studio = layer(x)
            wrapper = ParticleWrapper(host, network, strength)
            comfy = wrapper(lambda value, step: layer(value), dict(input=x, timestep=0., c={}))
            assert torch.equal(studio, comfy)
            torch.testing.assert_close(studio, base + delta * strength)
            if strength == 0.:
                assert torch.equal(studio, base)
    finally:
        mixer.close()


def test_export_is_immutable_and_never_applies_gain_twice(tmp_path):
    raw, digest, _ = checkpoint(tmp_path)
    unit = tmp_path / "unit.safetensors"
    for bad in (0, False, True, -1, 5.01, float("inf"), float("nan"), "1"):
        with pytest.raises(ValueError, match="native strength"):
            export_unit_strength(raw, unit, native_strength=bad, source_sha256=digest)
    with pytest.raises(ValueError, match="digest"):
        export_unit_strength(raw, unit, native_strength=GAIN, source_sha256="0" * 64)
    with pytest.raises(FileExistsError):
        export_unit_strength(raw, raw, native_strength=GAIN, source_sha256=digest)
    assert not unit.exists() and file_hash(raw) == digest
    saved = export_unit_strength(raw, unit, native_strength=5, source_sha256=digest)
    with pytest.raises(FileExistsError):
        export_unit_strength(raw, unit, native_strength=.625, source_sha256=digest)
    with pytest.raises(ValueError, match="already"):
        export_unit_strength(unit, tmp_path / "again", native_strength=GAIN, source_sha256=saved)
    assert file_hash(unit) == saved and not (tmp_path / "again").exists()
    below_one = tmp_path / "subunit.safetensors"
    export_unit_strength(raw, below_one, native_strength=.625, source_sha256=digest)
    key = "branches.0.up.weight"
    assert torch.equal(load_file(below_one)[key], load_file(raw)[key] * .625)


@pytest.mark.parametrize("damage", ["format", "weights", "step", "provenance", "missing", "extra", "dtype", "nan", "overflow"])
def test_invalid_source_cannot_publish(tmp_path, damage):
    raw, _, _ = checkpoint(tmp_path)
    metadata, state = read_metadata(raw), load_file(raw)
    last = "branches.7.up.weight"
    if damage in ("format", "weights", "step"):
        metadata[damage] = dict(format="other", weights="ema", step=0)[damage]
    elif damage == "provenance":
        del metadata["model_identity"]
    elif damage == "missing":
        del state[last]
    elif damage == "extra":
        state["branches.8.up.weight"] = state[last].clone()
    elif damage == "dtype":
        state[last] = state[last].half()
    elif damage == "nan":
        state["particles"][0, 0] = float("nan")
    else:
        state[last][0, 0] = torch.finfo(torch.float32).max
    bad, output = tmp_path / "bad.safetensors", tmp_path / "unit.safetensors"
    save_file(state, bad, metadata={"anima": canonical(metadata)})
    with pytest.raises(ValueError):
        export_unit_strength(bad, output, native_strength=GAIN, source_sha256=file_hash(bad))
    assert not output.exists()

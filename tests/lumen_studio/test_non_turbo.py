from dataclasses import asdict
import json
from math import log
from types import SimpleNamespace

import pytest
import torch

from lumen_studio.backends.regular import DPM2MScheduler, RegularRuntime
from lumen_studio.cache import TargetCache
from lumen_studio.contracts import atomic_json, digest
from lumen_studio.dataset import compile_manifest
from lumen_studio.model_profiles import REGULAR_MODEL, TURBO, TURBO_MODEL, load_runtime, model_profile, non_turbo
from lumen_studio.native_targets import prepare_targets
from lumen_studio.prepare import ROOT
from lumen_studio.prepare_regular import native_weights, prepare_regular


def test_modes_and_preparation_reuse_are_bound_to_checkpoint_and_sampler(tmp_path):
    model = tmp_path / "model"
    profile = non_turbo()
    lock = json.loads((ROOT / "configs/anima/model.lock.json").read_text())
    pins = dict(repo=lock["tokenizer_repo"], revision=lock["tokenizer_revision"], transformer_sha256=None)
    atomic_json(model / "anima-lock.json", dict(model=REGULAR_MODEL, sampling=asdict(profile), source=pins))
    assert model_profile(model) == profile
    assert prepare_regular(model, None, profile) == model
    with pytest.raises(ValueError, match="new model directory"):
        prepare_regular(model, None, non_turbo(40))
    custom = tmp_path / "different.safetensors"
    custom.write_bytes(b"different source")
    with pytest.raises(ValueError, match="new model directory"):
        prepare_regular(model, custom, profile)
    with pytest.raises(ValueError, match="Requested turbo"):
        load_runtime(model, mode="turbo")
    atomic_json(model / "anima-lock.json", dict(model=TURBO_MODEL))
    assert model_profile(model) == TURBO
    with pytest.raises(ValueError, match="Requested non-turbo"):
        load_runtime(model, mode="non-turbo")


@pytest.mark.parametrize("prefix", ["", "net.", "model.diffusion_model."])
def test_local_depth_inference_preserves_all_blocks_and_conditioner(prefix):
    keys = ["blocks.0.test", "blocks.1.test", "blocks.2.test", "llm_adapter.blocks.7.test"]
    state = {prefix + k: i for i, k in enumerate(keys)}
    normalized, layers = native_weights(state)
    assert layers == 3 and normalized == {"net." + k: i for i, k in enumerate(keys)}
    del state[prefix + keys[1]]
    with pytest.raises(ValueError, match="contiguous"):
        native_weights(state)


def test_simple_grid_and_dpmpp_2m_history():
    sampler = DPM2MScheduler(3, 3, 1000, "cpu")
    sigmas = [3 * t / (1 + 2 * t) for t in (1., .667, .334)] + [0.]
    assert sampler.sigmas.tolist() == pytest.approx(sigmas)
    assert sampler.timesteps.tolist() == pytest.approx([s * 1000 for s in sigmas[:-1]])
    latent = torch.tensor(1.)
    latent = sampler.advance(torch.tensor(.5), latent)
    first = .5 + .5 * sigmas[1]
    assert latent.item() == pytest.approx(first)
    second_clean = first + sigmas[1] * .25
    ratio = log(sigmas[1] / sigmas[2]) / (2 * log(1 / sigmas[1]))
    estimate = second_clean + ratio * (second_clean - .5)
    expected = estimate + (first - estimate) * sigmas[2] / sigmas[1]
    latent = sampler.advance(torch.tensor(-.25), latent)
    assert latent.item() == pytest.approx(expected)
    assert sampler.advance(torch.tensor(.125), latent).item() == pytest.approx(expected - sigmas[2] * .125)


def test_guidance_advances_the_path_with_frozen_negative_branch(tiny):
    tiny.sampling = non_turbo(3, cfg=4)
    tiny.mixer.strengths = {"slider": 1}
    def negative(latent, timestep, embedding):
        assert not tiny.mixer.strengths
        return torch.ones_like(latent)
    tiny.predict = negative
    scheduler = SimpleNamespace(advance=lambda velocity, latent: velocity)
    guided = RegularRuntime.step(tiny, scheduler, torch.tensor(3.), 500., torch.tensor(0.))
    assert guided.item() == 9 and tiny.mixer.strengths == {"slider": 1}


def test_regular_target_cache_covers_every_step_and_reuses_shards(tmp_path, tiny):
    profile = tiny.sampling = non_turbo(4)
    tiny.scheduler = lambda steps: DPM2MScheduler(steps, profile.shift, 1000, "cpu")
    tiny.step = lambda *args: RegularRuntime.step(tiny, *args)
    manifest = compile_manifest("dev")
    row = manifest["rows"][0]
    row["seeds"] = row["seeds"][:1]
    manifest["rows"] = [row]
    manifest["sha256"] = digest({k: v for k, v in manifest.items() if k != "sha256"})
    index = prepare_targets(tiny, manifest, row["variation"], tmp_path)
    assert index["identity"]["steps"] == 4 and index["identity"]["cfg"] == 4.5
    cache = TargetCache(tmp_path)
    assert [cache[i]["step_index"] for i in range(len(cache))] == [0, 1, 2, 3] * 2
    assert [cache[i]["position"] for i in range(len(cache))] == [0, 3, 6, 9] * 2
    assert torch.equal(cache[0]["latent"], cache[4]["latent"])
    assert not torch.equal(cache[1]["latent"], cache[5]["latent"])
    tiny.predict = lambda *_: pytest.fail("recomputed a completed target")
    again = prepare_targets(tiny, manifest, row["variation"], tmp_path)
    assert again["fingerprint"] == index["fingerprint"]


@pytest.mark.parametrize("joint2", [False, True])
def test_comfy_raw_and_mixed_guidance_batch(tmp_path, joint2):
    from torch import nn
    from comfy_particle import ParticleWrapper
    from particle_io import ParticleNetwork
    from lumen_studio.particles import ParticleAdapter

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            for name in ("attn1", "attn2"):
                attn = nn.Module()
                for leaf in ("to_q", "to_k", "to_v"):
                    setattr(attn, leaf, nn.Linear(4, 4))
                attn.to_out = nn.Sequential(nn.Linear(4, 4))
                setattr(self, name, attn)

    transformer = nn.Module()
    transformer.transformer_blocks = nn.ModuleList([Block(), Block()])
    adapter = ParticleAdapter(transformer, joint2=joint2)
    with torch.no_grad():
        adapter.branches[0].up.weight.fill_(1.)
    path = tmp_path / "raw.safetensors"
    adapter.export(path, model_identity=dict(model=REGULAR_MODEL), normalization={"scale": 1},
                   manifest_hash="a" * 64, step=1)
    with pytest.raises(ValueError, match="block count"):
        ParticleNetwork.load(path, block_count=1)
    network, _ = ParticleNetwork.load(path, block_count=2)
    if joint2:
        assert {id(branch.net) for branch in network.branches} == {id(network.net)}
    # Provide the Comfy projection names on the host.
    from particle_io import comfy_name
    modules = dict(transformer.named_modules())
    class Host(nn.Module):
        def named_modules(self):
            return [(comfy_name(n), modules[n]) for n in network.names]
    wrapper = ParticleWrapper(Host(), network, 1., conditional_only=True)
    value = torch.ones(4, 2, 4)
    layer = modules[network.names[0]]
    before = layer(value).detach()
    def call(x, timestep):
        return layer(x)
    mixed = wrapper(call, dict(input=value, timestep=0., c={}, cond_or_uncond=[1, 0]))
    assert torch.equal(mixed[:2], before[:2])
    assert not torch.equal(mixed[2:], before[2:])
    torch.testing.assert_close(
        mixed[2:], before[2:] + adapter.branches[0](value[2:], adapter.particles), atol=0, rtol=0
    )
    assert torch.equal(layer(value), before)

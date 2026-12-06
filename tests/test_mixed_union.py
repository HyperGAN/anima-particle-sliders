"""Run the calibrated native union solver, file loader and repeated merges on both branch sizes."""
import json

import pytest
import torch
from safetensors import safe_open

from lumen_studio import particle_merge
from lumen_studio.model_profiles import REGULAR_MODEL
from lumen_studio.particles import ParticleAdapter
from test_explicit_scoped import runtime_fixture


@pytest.mark.parametrize("architectures", [(False, False), (True, True), (False, True)])
def test_signed_rack_union_round_trip(tmp_path, monkeypatch, architectures):
    rt = runtime_fixture()
    # The regular product supports any positive depth with eight native projections per block.
    rt.identity = dict(model=REGULAR_MODEL, fixture="tiny deterministic CPU transformer")
    layout = list(dict(rt.transformer.named_modules()).items())
    def render(prompt, seed, **kw):
        rng = torch.Generator().manual_seed(seed)
        for step in range(10):
            for name, module in layout:
                if name in rt.mixer.adapters["a"].names:
                    module(torch.randn(24, module.in_features, generator=rng).to(module.weight))
        return None

    rt.render = render
    original_collect = particle_merge.collect
    monkeypatch.setattr(particle_merge, "collect",
        lambda *args: original_collect(*args[:-1], min(args[-1], 512)))
    monkeypatch.delenv("NANOGPT_API_KEY", raising=False)
    for index, (name, winner) in enumerate(zip(("a", "b"), architectures, strict=True)):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8 + index)
            adapter = ParticleAdapter(rt.transformer, winner=winner)
            with torch.no_grad():
                for branch in adapter.branches:
                    # Independent signed effects with a well-conditioned exact rank-one fit.
                    # Make the two outputs identifiable on the held-out seed.
                    branch.down.weight.zero_()
                    branch.down.weight[0, index] = 1
                    branch.up.weight.zero_()
                    branch.up.weight[index, 0] = 1
                    for layer in branch.routed.net[::2]:
                        layer.weight.zero_()
                        layer.bias.zero_()
                        layer.weight[0, 0] = 1
        path = tmp_path / f"{name}.safetensors"
        adapter.export(path, model_identity=rt.identity, normalization={"scale": 1.},
                       manifest_hash="b" * 64, step=1)
        loaded = particle_merge.load_for_runtime(rt, path)
        x = torch.randn(11, loaded.branches[0].down.in_features)
        direct = loaded.branches[0](x, loaded.particles)
        ungained = loaded.branches[0].up(loaded.branches[0].routed(loaded.branches[0].down(x), loaded.particles))
        torch.testing.assert_close(direct, ungained * getattr(loaded, "source_gain", 1.))
        torch.testing.assert_close(direct, adapter.branches[0](x, adapter.particles))
        if not winner:
            padded = particle_merge.pad_branch(loaded.branches[0], 16)
            torch.testing.assert_close(direct, padded(x, loaded.particles))
        rt.mixer.add(name, loaded)

    strengths = {"a": -.7, "b": .6}
    path = tmp_path / "union.safetensors"
    scores, _ = particle_merge.fit(rt, strengths, "portrait", 13, 512, 512, path, lambda *_: None)
    assert scores["ensemble_retention"] > 0 and min(scores["block_retention"]) > 0
    with safe_open(path, framework="pt") as f:
        header = json.loads(f.metadata()["anima"])
    assert header["blocks"] == 2
    assert header["format"] == (particle_merge.V2_UNION_FORMAT if any(architectures) else particle_merge.FORMAT)
    assert header["architecture"]["rank"] == (16 if any(architectures) else 8)
    merged = particle_merge.load_for_runtime(rt, path)
    assert torch.isfinite(merged.branches[0](x, merged.particles)).all()
    if architectures == (False, True):
        rt.mixer.add("union", merged)
        path = tmp_path / "remerge.safetensors"
        scores, _ = particle_merge.fit(rt, {"union": .8, "a": -.2}, "portrait", 8, 512, 512,
                                       path, lambda *_: None)
        assert len(scores["block_retention"]) == 3 and min(scores["block_retention"]) > 0
        assert len(particle_merge.load_for_runtime(rt, path).branches[0].blocks) == 3


def test_archived_rack_admission_only_accepts_replayed_format_and_model():
    from lumen_studio.provenance import ROOT
    profiles = json.loads((ROOT / "configs/anima/rack-inference-profiles.json").read_bytes())["profiles"]
    for row in profiles:
        meta = {"format": row["format"], "model_identity": row["source"]}
        assert particle_merge.rack_identity_accepted(meta, row["current"])
        assert not particle_merge.rack_identity_accepted(dict(meta, format="unreplayed"), row["current"])
        for name in ("model", "sha256", "runtime_sha256", "environment_sha256"):
            assert not particle_merge.rack_identity_accepted(meta, row["current"] | {name: "different"})

"""CPU software checks. No model download, teacher generation or optimizer updates."""
import json
from importlib.metadata import version
from pathlib import Path

import pytest
import torch

from lumen_studio.comparison import ARCHITECTURES, BASE, V2, ComparisonCritic
from lumen_studio.particles import ParticleAdapter
from lumen_studio_scoped import open_training, open_inference
from test_explicit_scoped import arguments, cache_fixture, runtime_fixture


@pytest.mark.skipif(version("particlegan") != "0.16.2", reason="paired trainer uses the cycle28 installation")
@pytest.mark.parametrize("architecture", [BASE, V2])
def test_fresh_resume_and_raw_load(tmp_path, architecture):
    runtime = runtime_fixture()
    cache = cache_fixture(tmp_path / "cache", runtime)
    args = arguments(runtime, cache, tmp_path / "fresh")
    args.update(architecture=architecture, preset="unified_v17")
    owner = open_training(**args)
    try:
        spec = ARCHITECTURES[architecture]
        assert owner.step == 0 and owner.game.recipe.ema_decay == 0
        assert owner.game.prior.z is owner.adapter.particles
        assert owner.adapter.particles.shape == (spec.particles, 4)
        for branch in owner.adapter.branches:
            assert branch.down.out_features == spec.rank and branch.routed.net[0].out_features == spec.branch_width
            assert torch.count_nonzero(branch.up.weight) == 0
        assert owner.game.critic.mix.out_features == spec.critic_tokens * spec.critic_width
        full, raw = owner.entry_FULL, owner.entry_RAW
    finally:
        owner.close()
    owner = open_training(**(args | dict(mode="resume", directory=tmp_path / "resume", resume=full)))
    owner.close()
    with pytest.raises(ValueError, match="FULL options"):
        open_training(**(args | dict(mode="resume", directory=tmp_path / "wrong", resume=full,
                                     architecture=V2 if architecture == BASE else BASE)))
    owner = open_inference(runtime, "finalform", raw=raw)
    owner.close()
    adapter = ParticleAdapter.for_export(runtime.transformer, raw.path)
    adapter.load_export(raw.path, model_identity=runtime.identity)
    assert adapter.branches[0].down.out_features == spec.rank


def test_local_critic_averages_scores_over_native_sites():
    critic = ComparisonCritic(V2, (1, 5, 1, 3, 2))
    field = torch.randn(2, 5, 1, 3, 2, requires_grad=True)
    score = critic(field, None)
    separate = [critic(field[:, :, :, y:y+1, x:x+1], None) for y in range(3) for x in range(2)]
    torch.testing.assert_close(score, torch.stack(separate).mean(0))
    grad, = torch.autograd.grad(score.sum(), field, create_graph=True)
    assert torch.isfinite(torch.autograd.grad(grad.square().sum(), field)[0]).all()


def test_prepare_once_and_bind_disjoint_runs(tmp_path, monkeypatch):
    product = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(product / "research/vibe-regime"))
    import comparison_inputs as inputs
    spec = inputs.catalog_spec(product)
    groups = [set(row["id"] for row in spec[group])
              for group in ("teaching", "watched", "search", "ranking", "confirmation")]
    assert sum(map(len, groups)) == len(set.union(*groups))
    calls = []
    def prepare(directory):
        calls.append(directory)
        for f in inputs.FILES:
            path = directory / f
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(spec if f == "spec.json" else {}))
    for architecture in (BASE, V2):
        run = tmp_path / architecture
        run.mkdir()
        directory, identity = inputs.shared_inputs(tmp_path / "inputs", {"seed": 1}, prepare)
        inputs.bind_inputs(run, directory, identity, architecture)
    assert len(calls) == 1
    assert (tmp_path / BASE / "targets").samefile(tmp_path / V2 / "targets")
    (calls[0] / "targets/index.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="Frozen comparison inputs"):
        inputs.shared_inputs(tmp_path / "inputs", {"seed": 1}, prepare)


def test_exported_rank8_retains_top_singular_directions_and_native_gain():
    from release_tools.distill import rank8_factors
    up = torch.diag(torch.arange(16, 0, -1).float())
    left, right = rank8_factors(up, torch.eye(16))
    expected = up * .5
    expected[8:] = 0
    assert left.shape == (16, 8) and right.shape == (8, 16)
    torch.testing.assert_close(left @ right, expected)

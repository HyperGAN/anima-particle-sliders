from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/paired-transfer"))
from stock_loss_paths import LossPathObserver, parts


def test_opposing_paths_are_reported_separately():
    total = torch.tensor([1., 0.])
    via = 3 * total
    split = parts(total, via, -total)
    assert split["logit_direct_cosine"] == pytest.approx(-1.)
    assert split["direct_norm_share"] == pytest.approx(2 / 5)
    assert split["logit_toward_projection"] == pytest.approx(3.)
    assert split["direct_toward_projection"] == pytest.approx(-2.)


@pytest.mark.parametrize("weight", [0., 2.])
def test_records_the_loss_once_and_leaves_the_native_update_alone(weight):
    blend = nn.Module()
    blend.mask = nn.Linear(2, 1, bias=False)
    blend.displacement = nn.Parameter(torch.tensor([1., 2.]))
    with torch.no_grad():
        blend.mask.weight.fill_(1.)
    adapter = SimpleNamespace(field_blend=blend)
    critic = nn.Linear(2, 1, bias=False).requires_grad_(False)
    with torch.no_grad():
        critic.weight.copy_(torch.tensor([[1., -1.]]))
    opt = torch.optim.SGD(blend.parameters(), lr=.25)
    fake = blend.displacement + blend.mask.weight.flatten()
    calls = []
    def native(fake_logits, real_logits):
        calls.append(True)
        return fake_logits.sum() - real_logits.sum() + weight * fake.sum()
    game = SimpleNamespace(critic=critic, opt_g=opt, completed_steps=0,
                           loss=SimpleNamespace(g_loss=native))
    observer = LossPathObserver(game, adapter, [1])
    try:
        real = torch.tensor([0., 0.])
        value = game.loss.g_loss(critic(fake), critic(real))
        assert all(p.grad is None for p in blend.parameters())
        value.backward()
        expected = torch.tensor([1. + weight, -1. + weight])
        torch.testing.assert_close(blend.displacement.grad, expected)
        opt.step()
        observer.finish_step(1)
        row, = observer.rows
        assert row["field"]["logit_norm"] == pytest.approx(2**.5)
        assert row["field"]["direct_norm"] == pytest.approx(2**.5 * weight)
        for name in ("mask", "displacement"):
            assert row[name]["update_descent_cosine"] == pytest.approx(1.)
            assert row[name]["update_norm"] == pytest.approx(.25 * expected.norm().item())
    finally:
        observer.close()
    assert game.loss.g_loss is native
    assert len(calls) == 1

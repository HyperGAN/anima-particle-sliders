from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize('mode', ('radial', 'learned-sign', 'radial-shuffled'))
def test_centered_and_trainable(mode, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'research/paired-transfer'))
    from dose_curvature import CurvatureCritic

    torch.manual_seed(801)
    critic = CurvatureCritic(mode)
    reference = torch.randn(3, 8, 4, 4)
    neutral = torch.randn_like(reference)
    condition = torch.cat((reference.flatten(1), neutral.flatten(1)), 1)
    torch.testing.assert_close(critic(torch.zeros_like(reference), condition), torch.zeros(3), atol=1e-7, rtol=0)
    if mode == 'learned-sign':
        assert critic.curvature.item() == 0.
    sample = torch.randn_like(reference).requires_grad_()
    critic(sample, condition).sum().backward()
    assert sample.grad.isfinite().all() and sample.grad.norm().item() > 0
    assert critic.curvature.grad.abs().item() > 0

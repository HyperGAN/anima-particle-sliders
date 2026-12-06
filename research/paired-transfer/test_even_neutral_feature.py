import pytest
import torch

from lumen_studio.shared_displacement import FEATURE_RESIDUALS, NeutralFieldResidual


@pytest.mark.parametrize("shape", [(2, 3, 5, 4), (2, 3, 2, 1, 4)])
def test_matched_features_have_identical_magnitude_and_separate_parity(shape):
    x = torch.linspace(-3, 3, torch.tensor(shape).prod().item()).reshape(shape)
    even, odd = [NeutralFieldResidual(3, mode) for mode in FEATURE_RESIDUALS]
    assert sum(p.numel() for p in even.parameters()) == sum(p.numel() for p in odd.parameters()) == 21
    for module in (even, odd):
        assert torch.count_nonzero(module(x)) == 0
        with torch.no_grad():
            module.feature_weight.copy_(torch.eye(3))
    torch.testing.assert_close(even(-x), even(x), atol=0, rtol=0)
    torch.testing.assert_close(odd(-x), -odd(x), atol=0, rtol=0)
    torch.testing.assert_close(even(x).abs(), odd(x).abs(), atol=0, rtol=0)
    for module in (even, odd):
        module(x).square().sum().backward()
        assert torch.isfinite(module.feature_weight.grad).all() and module.feature_weight.grad.abs().sum() > 0

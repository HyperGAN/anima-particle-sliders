import pytest
import torch

from lumen_studio.shared_displacement import FIELD_RESIDUALS, NeutralFieldResidual


@pytest.mark.parametrize("mode", FIELD_RESIDUALS)
@pytest.mark.parametrize("shape", [(2, 3, 2, 5), (2, 3, 1, 4, 5)])
def test_affine_neutral_field_uses_the_same_map_at_arbitrary_positions(mode, shape):
    source = torch.arange(torch.tensor(shape).prod()).reshape(shape).float().div(128)
    head = NeutralFieldResidual(3, mode)
    assert head(source).count_nonzero()==0
    with torch.no_grad():
        head.weight[0, 1] = .25
        head.bias[2] = -.375
    output = head(source)
    expected = torch.zeros_like(source)
    values = source[:, 1]
    if mode == "neutral-field-affine-pooled":
        values = values.mean(dim=tuple(range(1, values.ndim)), keepdim=True)
    expected[:, 0] = .25 * values
    expected[:, 2] = -.375
    torch.testing.assert_close(output.expand_as(expected), expected)
    output.sum().backward()
    assert head.weight.grad.abs().sum()>0 and head.bias.grad.abs().sum()>0

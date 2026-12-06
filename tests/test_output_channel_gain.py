import pytest
import torch

from lumen_studio.shared_displacement import SharedCaptionDisplacement


@pytest.mark.parametrize("sites", [(5,), (3, 7), (2, 3, 7)])
def test_output_gains_are_shared_at_every_site(sites):
    head = SharedCaptionDisplacement(scalar_gain=True, output_channels=3)
    field = torch.ones(2, 3, *sites)
    torch.testing.assert_close(head.scale_channels(field), field, rtol=0, atol=0)
    with torch.no_grad():
        head.channel_log_gains.copy_(torch.tensor([1., -1., 0.]))
    actual = head.scale_channels(field).flatten(2)
    expected = torch.tensor([1., -1., 0.]).exp().reshape(1, 3, 1)
    torch.testing.assert_close(actual, expected.expand_as(actual))
    torch.testing.assert_close(actual[:, :, 0].log().mean(1), torch.zeros(2))
    actual[:, 0].mean().backward()
    assert head.channel_log_gains.grad.abs().min() > 0
    with pytest.raises(ValueError, match="native field"):
        head.scale_channels(torch.ones(2, 4, *sites))

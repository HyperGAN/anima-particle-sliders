import torch

from lumen_studio.shared_displacement import SharedCaptionDisplacement


def test_redistribution_changes_token_strength_without_changing_field_gain():
    torch.manual_seed(409)
    head = SharedCaptionDisplacement(scalar_gain=True, caption_bin_gain=True)
    text = torch.randn(3, 4, 16)
    branch = lambda query, _: torch.zeros_like(query)
    with torch.no_grad():
        head.displacement.fill_(1.)
    original, gain = head(text, branch, None)
    torch.testing.assert_close(original, torch.ones_like(original))
    with torch.no_grad():
        head.bin_weights[0, 0] = 1.
    edited, same_gain = head(text, branch, None)
    assert gain.ndim == 0 and head.mask is None
    torch.testing.assert_close(gain, same_gain)
    assert not torch.equal(edited[:, 0], edited[:, 1])
    torch.testing.assert_close(edited.log().mean(dim=1), torch.zeros_like(edited[:, 0]), atol=1e-6, rtol=0)
    edited[:, 0].sum().backward()
    assert head.bin_weights.grad.abs().sum() > 0

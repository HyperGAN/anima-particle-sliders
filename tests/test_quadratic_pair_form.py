"""The quadratic paired reduction must use the same learned encoder on both arguments."""
import math

import pytest
import torch

from lumen_studio.edit_coordinate_critic import EditCoordinateCritic, PAIR_SCALARS


@pytest.mark.parametrize("variant", PAIR_SCALARS)
def test_quadratic_pair_uses_same_weights_and_sample_gradient(variant):
    torch.manual_seed(5481)
    model = EditCoordinateCritic(6, 1.7, mode="edit-quadratic", edit_rms=.4, sigma=.2,
                                 pair_variant=variant,neutral_rms=.8)
    ref,neutral = (torch.randn(3,6,2,5) for _ in range(2))
    condition = torch.cat((ref,neutral),1)
    sample = torch.randn_like(ref,requires_grad=True)
    # Run one training forward to initialize the spectral estimate, then freeze it for this identity.
    model(sample.detach(),condition)
    model.eval()
    actual = model(sample,condition)
    kind,subtract = PAIR_SCALARS[variant]
    scale = math.hypot(.4,.2*1.7)

    def encode(candidate):
        u = ((candidate-neutral)/scale).flatten(2).transpose(1,2)
        c = (((ref-neutral) if kind=="reference-edit" else neutral*.5)/scale).flatten(2).transpose(1,2)
        q = model.gains[0]*model.self_term(u) + model.gains[1]*model.cross_term(c)
        return ((u*q).mean(-1)+(u@model.linear)/math.sqrt(6)).mean(1)

    expected = encode(ref+1.7*sample)
    if subtract:
        expected = expected-encode(ref)
        torch.testing.assert_close(model(torch.zeros_like(sample),condition),torch.zeros(3),rtol=0,atol=0)
    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
    left = torch.autograd.grad(actual.sum(),sample)[0]
    right = torch.autograd.grad(expected.sum(),sample)[0]
    torch.testing.assert_close(left,right,rtol=1e-5,atol=1e-7)
    assert left.abs().max()>0

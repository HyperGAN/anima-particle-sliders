import pytest
import torch

from lumen_studio.edit_coordinate_critic import EditCoordinateCritic, MODES


def test_centering_rejects_joint_translation_without_changing_the_residual():
    torch.manual_seed(782)
    ref, neutral, off, translation = (torch.randn(3, 8, 4, 4) for _ in range(4))
    for mode in MODES:
        model = EditCoordinateCritic(8, 1., mode=mode, edit_rms=.04, sigma=.15)
        cond = torch.cat((ref.flatten(1), neutral.flatten(1)), 1)
        moved = torch.cat(((ref+translation).flatten(1), (neutral+translation).flatten(1)), 1)
        model(off, cond)
        model.eval()
        if mode == 'absolute-quadratic':
            assert not torch.allclose(model(off, cond), model(off, moved))
        else:
            torch.testing.assert_close(model(off, cond), model(off, moved), atol=1e-6, rtol=1e-5)
        assert model.feature_scale.item() == pytest.approx((.04**2+.15**2)**.5)


def test_all_trainable_terms_receive_adversarial_gradient():
    torch.manual_seed(931)
    ref, neutral = (torch.randn(2, 8, 4, 4) for _ in range(2))
    noise = torch.randn_like(ref) * .15
    cond = torch.cat((ref.flatten(1),neutral.flatten(1)), 1)
    model = EditCoordinateCritic(8, 1., mode=MODES[0], edit_rms=.05, sigma=.15)
    real = model(noise,cond)
    fake = model(noise+.5*(neutral-ref),cond)
    torch.nn.functional.softplus(fake-real).mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0 for p in model.parameters())

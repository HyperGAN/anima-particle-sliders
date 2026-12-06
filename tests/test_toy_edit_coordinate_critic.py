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


def test_initial_only_critic_matches_first_score_and_trains_with_unconstrained_matrices():
    def make_critic():
        torch.manual_seed(5197)
        return EditCoordinateCritic(8, 1., mode="edit-quadratic", edit_rms=.04, sigma=.15)

    stock = make_critic()
    plain = make_critic()
    plain.materialize_initial_matrices()
    sample = torch.randn(3, 8, 4, 4)
    condition = torch.randn(3, 2 * 8 * 4 * 4)
    torch.testing.assert_close(stock(sample, condition), plain(sample, condition), rtol=0, atol=0)
    layers = ((stock.self_term, plain.self_term), (stock.cross_term, plain.cross_term))
    for normalized, unconstrained in layers:
        torch.testing.assert_close(normalized.weight, unconstrained.weight, rtol=0, atol=0)
        assert set(unconstrained.state_dict()) == {"weight"}
        assert unconstrained.weight.requires_grad
    plain(sample, condition).mean().backward()
    assert all(layer.weight.grad.abs().sum() > 0 for _, layer in layers)
    initial = plain.self_term.weight.detach().clone()
    with torch.no_grad():
        plain.self_term.weight.mul_(4)
    plain(sample, condition)
    torch.testing.assert_close(plain.self_term.weight, 4 * initial, rtol=0, atol=0)

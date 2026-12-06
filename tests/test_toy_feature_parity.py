import torch

from lumen_studio.even_pair import FeatureParityCritic, MODES


def test_all_comparisons_are_centered_and_backpropagate():
    torch.manual_seed(37)
    ref = torch.randn(2, 8, 4, 4)
    cond = torch.cat((ref.flatten(1), torch.randn_like(ref).flatten(1)), 1)
    for mode in MODES:
        critic = FeatureParityCritic(8, 1., width=16, mode=mode)
        torch.testing.assert_close(critic(torch.zeros_like(ref), cond), torch.zeros(2), atol=1e-7, rtol=0)
        sample = (.1 * torch.randn_like(ref)).requires_grad_()
        critic(sample, cond).sum().backward()
        assert sample.grad.isfinite().all() and sample.grad.norm() > 0
        assert all(p.grad is not None and p.grad.isfinite().all() for p in critic.parameters())


def test_odd_control_reverses_sign_on_exchanging_paired_fields():
    torch.manual_seed(39)
    ref, target, neutral = (torch.randn(2, 8, 4, 4) for _ in range(3))
    model = FeatureParityCritic(8, 1., width=16, mode='pair-odd')
    def score(reference,candidate):
        return model(candidate-reference, torch.cat((reference.flatten(1),neutral.flatten(1)), 1))
    score(ref,target)
    model.eval()
    torch.testing.assert_close(score(ref,target), -score(target,ref), atol=1e-6, rtol=1e-5)

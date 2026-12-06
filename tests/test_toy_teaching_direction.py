from pathlib import Path

import torch


def test_scene_intercept_changes_level_and_initially_preserves_direction(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'research/paired-transfer'))
    from teaching_direction import SceneIntercept

    torch.manual_seed(22)
    centered = SceneIntercept('centered')
    shifted = SceneIntercept('intercept')
    shifted.load_state_dict(centered.state_dict())
    centered.eval(); shifted.eval()
    ref, neutral = torch.randn(2, 8, 4, 4), torch.randn(2, 8, 4, 4)
    cond = torch.cat((ref.flatten(1), neutral.flatten(1)), 1)
    x = (.1 * torch.randn_like(ref)).requires_grad_()
    base = centered(x, cond)
    torch.testing.assert_close(shifted(x, cond), base)
    with torch.no_grad():
        shifted.bias_gain.fill_(.5)
    changed = shifted(x, cond)
    assert not torch.allclose(changed, base)
    torch.testing.assert_close(torch.autograd.grad(changed.sum(), x)[0], torch.autograd.grad(base.sum(), x)[0])


def test_direction_reference_reverses_on_the_two_sides(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'research/paired-transfer'))
    from teaching_direction import evaluate

    class FixedDirection(torch.nn.Module):
        def __init__(self, direction):
            super().__init__()
            self.direction = direction

        def forward(self, response, condition):
            return (response * self.direction).flatten(1).sum(1)

    neutral = torch.randn(3, 8, 4, 4)
    mask = torch.zeros(3, 1, 4, 4)
    mask[:, :, :2, :2] = 1
    ref = neutral + mask * torch.randn_like(neutral)
    for fraction, sign in ((.5, 1), (1.5, -1)):
        g = neutral + fraction * (ref - neutral)
        row = evaluate(FixedDirection(ref-g), 8, neutral, ref, g, mask)
        assert row['residual_cosine'] > .999
        assert sign * row['target_direction_cosine'] > .999
        assert row['in_target_region'] == 1.

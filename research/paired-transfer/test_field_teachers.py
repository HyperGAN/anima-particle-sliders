from types import SimpleNamespace

import pytest
import torch

from effect_trials import FIELD_EFFECTS, Scenes


@pytest.mark.parametrize("effect", FIELD_EFFECTS)
def test_field_teachers_edit_only_the_registered_channel_and_use_the_neutral_caption(effect):
    data = Scenes.make(741123, 16, "cpu", effect)
    source = Scenes.make(741123, 16, "cpu", "constant")
    for key in ("x", "tokens", "group", "mask", "gate", "shift"):
        torch.testing.assert_close(getattr(data, key), getattr(source, key), rtol=0, atol=0)
    assert torch.equal(data.teacher_tokens, data.tokens) and data.mask.eq(1).all()

    def predict(x, t, caption):
        assert torch.equal(caption, data.tokens)
        return x

    rt = SimpleNamespace(predict=predict)
    neutral = data.x.float()
    result = []
    for dose in (0., .5, 1.):
        response = data.predictor(rt, dose, .125)(neutral, 27, torch.full_like(data.tokens, float("nan")))
        expected = neutral.clone()
        expected[:, 0] += dose * .125 * (neutral[:, 1] if effect == "field-shear" else 1.)
        torch.testing.assert_close(response, expected, rtol=0, atol=0)
        result.append(response)
    assert torch.equal(result[0], neutral) and not torch.equal(result[0], result[2])

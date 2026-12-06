from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from effect_trials import ALL_CURVED_FIELDS, CURVED_FIELDS, GATED_SHEAR, Scenes


@pytest.mark.parametrize("effect", ALL_CURVED_FIELDS)
def test_known_curves_are_local_and_use_the_unedited_input(effect):
    target = replace(Scenes.make(731, 16, "cpu", effect), curve=(.25, 2., .4))
    runtime = SimpleNamespace(predict=lambda x, t, text: x)
    original = target.x.clone()
    response = torch.tanh(original[:, 1] - .25)
    if effect == "field-magnitude":
        response = response.square() - .4
    if effect == GATED_SHEAR:
        response = response * original[:, 2].tanh()
    for dose in (0., .5, 1.):
        actual = target.predictor(runtime, dose, .8)(target.x, 0, target.tokens)
        expect = original.clone()
        expect[:, 0] += dose * .8 * response
        torch.testing.assert_close(actual, expect)
    torch.testing.assert_close(target.x, original)
    assert torch.equal(target.teacher_tokens, target.tokens)


def test_an_unbound_curved_teacher_is_rejected():
    target = Scenes.make(731, 16, "cpu", CURVED_FIELDS[0])
    with pytest.raises(ValueError, match="neutral-channel scale"):
        target.predictor(SimpleNamespace(predict=lambda x, t, text: x), 1., 1.)(target.x, 0, target.tokens)

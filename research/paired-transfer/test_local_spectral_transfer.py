"""CPU conformance checks for the synthetic local teachers and the critic ablation."""
from copy import deepcopy

import pytest
import torch
from torch.nn.utils import remove_spectral_norm

from effect_trials import LOCAL_FIELDS, Scenes, bind_curved_teacher
from lumen_studio.comparison import PairedFormCritic
from toy import COSMOS, UNET, runtime, trajectory


@pytest.mark.parametrize("family", (COSMOS, UNET))
@pytest.mark.parametrize("effect", LOCAL_FIELDS)
def test_teacher_preserves_protected_trajectory_and_fields(family, effect):
    rt = runtime(309, "cpu", family, trajectory_schedule="studio10")
    data = Scenes.make(310, 16, "cpu", effect)
    (data,), _ = bind_curved_teacher(rt, data)
    assert data.mask.flatten(1).sum(1).eq(8).all()
    protected = data.mask.eq(0).expand_as(data.x)
    neutral_states, neutral_end = trajectory(rt, data.x, data.tokens)
    for dose in (.5, 1.):
        states, end = trajectory(rt, data.x, data.tokens, predict=data.predictor(rt, dose, 1.))
        assert torch.equal(end[protected], neutral_end[protected])
        assert (end != neutral_end).any()
        for i, ((state, teacher), (neutral_state, _)) in enumerate(zip(states, neutral_states, strict=True)):
            assert torch.equal(state[protected], neutral_state[protected])
            base = rt.predict(state, rt.teacher_times[i], data.tokens)
            assert torch.equal(teacher[protected], base[protected])
            assert torch.equal(teacher[:, 1:], base[:, 1:])


def test_ordinary_critic_starts_at_first_effective_spectral_matrices():
    torch.manual_seed(13)
    spectral = PairedFormCritic(8, 1., spectral_norm=True)
    free, reference = deepcopy(spectral), deepcopy(spectral)
    for i in (0, 2, 4):
        reference.enc[i](torch.zeros(1, reference.enc[i].in_features))
        layer = remove_spectral_norm(free.enc[i])
        with torch.no_grad():
            layer.weight.copy_(reference.enc[i].weight)
    inputs = torch.randn(2, 4, 4, 16)
    assert torch.equal(spectral.enc(inputs), free.enc(inputs))
    assert sum(hasattr(m, 'weight_u') for m in spectral.modules()) == 3
    assert sum(hasattr(m, 'weight_u') for m in free.modules()) == 0

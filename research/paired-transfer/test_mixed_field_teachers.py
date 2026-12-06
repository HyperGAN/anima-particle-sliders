from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch

from effect_trials import MIXED_FIELDS, Scenes


@pytest.mark.parametrize("effect", MIXED_FIELDS)
def test_mixed_teacher_uses_both_components_and_one_common_dose(effect):
    data=replace(Scenes.make(17731,16,"cpu",effect),shear_scale=.25)
    def predict(x,t,caption):
        return x.float()+caption[:,0,0].view(-1,1,1,1,1)
    model=SimpleNamespace(predict=predict)
    base=predict(data.x,0,data.tokens)
    for dose in (0.,.5,1.):
        weight=MIXED_FIELDS[effect]
        cap=predict(data.x,0,data.tokens+dose*data.shift)
        expected=(cap-base)*(1-weight)
        expected[:,0]+=weight*dose*.25*base[:,1]
        measured=data.predictor(model,dose,.75)(data.x,0,torch.full_like(data.tokens,float("nan")))
        torch.testing.assert_close(measured,base+.75*expected)
    assert torch.equal(data.teacher_tokens,data.tokens)

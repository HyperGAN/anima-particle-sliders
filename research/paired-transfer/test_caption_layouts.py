import pytest
import torch

from effect_trials import CAPTION_LAYOUTS, Scenes, layout_record


@pytest.mark.parametrize("effect",CAPTION_LAYOUTS)
def test_global_teacher_moves_the_same_edit_without_spatial_information(effect):
    source=Scenes.make(741123,64,"cpu","constant")
    altered=Scenes.make(741123,64,"cpu",effect)
    for key in ("x","tokens","mask","group","gate"):
        torch.testing.assert_close(getattr(source,key),getattr(altered,key),rtol=0,atol=0)
    torch.testing.assert_close(altered.shift.square().sum((1,2)),source.shift.square().sum((1,2)))
    assert altered.mask.eq(1).all()
    assert altered.shift[:,:,4:].eq(0).all()
    if effect=="caption-salient":
        slots=altered.tokens[:,:,7].argmax(1)
        torch.testing.assert_close(altered.shift[torch.arange(64),slots],source.shift[:,0],rtol=0,atol=0)
        assert len(slots.unique())==4
    elif effect=="caption-last":
        torch.testing.assert_close(altered.shift[:,-1],source.shift[:,0],rtol=0,atol=0)
        assert altered.shift[:,:-1].eq(0).all()
    else:
        torch.testing.assert_close(altered.shift*2,source.shift[:,:1].expand_as(altered.shift),rtol=0,atol=0)
    assert layout_record(altered,16)["scenes"]==16

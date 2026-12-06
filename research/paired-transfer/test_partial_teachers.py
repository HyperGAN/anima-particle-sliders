import pytest
import torch
from effect_trials import Scenes
from partial_teachers import apply, exposed_full_ids


@pytest.mark.parametrize("effect", ("constant","quadrant"))
@pytest.mark.parametrize("seed", (431113,433339))
def test_only_the_eleven_exposed_partial_teachers_change(effect,seed):
    data = Scenes.make(seed+10000,64,"cpu",effect)
    full=exposed_full_ids(seed)
    assert len(set(full))==5 and len({i%4 for i in full})==4
    a,ra = apply(data,seed,"half-aligned")
    b,rb = apply(data,seed,"half-mixed")
    assert ra["full_ids"]==rb["full_ids"]==full and ra["applied"]!=rb["applied"]
    same = full + list(range(16,64))
    partial=ra["partial_ids"]
    assert torch.equal(a.shift[same],data.shift[same]) and torch.equal(b.shift[same],data.shift[same])
    raw=data.shift[partial].flatten(1)
    for candidate,cosine in ((a,1.),(b,.5)):
        delta=candidate.shift[partial].flatten(1)
        torch.testing.assert_close(delta.norm(dim=1),raw.norm(dim=1)*.5)
        torch.testing.assert_close(torch.nn.functional.cosine_similarity(delta,raw),torch.full((11,),cosine))
        for key in ("tokens","x","mask","gate","group"):
            assert torch.equal(getattr(candidate,key),getattr(data,key))

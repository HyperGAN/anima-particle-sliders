import torch

from lumen_studio.leaf_router import CaptionLeafRouter


def test_routes_and_initial_gradient():
    torch.manual_seed(331)
    model=CaptionLeafRouter()
    caption=torch.randn(16,4,16)
    flat=caption.flatten(1)
    torch.testing.assert_close(model.routes(flat).sum(1),torch.ones(16))
    edit,mask=model(caption,lambda x,p:x*0,None)
    (mask*torch.randn_like(mask)).sum().backward()
    for p in (model.leaf_logits,model.feature_logits,model.threshold,model.log_slope):
        assert p.grad is not None and p.grad.abs().sum()>0
    assert edit.abs().max()>0 and mask.shape==(16,1,1,4,4)
    model.set_step(511,512)
    assert model.temperature.item()==8


def test_shuffle_is_per_scene_and_only_changes_router():
    torch.manual_seed(341)
    caption=torch.randn(3,4,16)
    model=CaptionLeafRouter()
    null=CaptionLeafRouter(shuffle_features=True)
    null.load_state_dict(model.state_dict())
    flat=caption.flatten(1)
    shuffled=null.routing_input(flat)
    torch.testing.assert_close(shuffled[1],null.routing_input(flat[1:2])[0])
    torch.testing.assert_close(shuffled.sort().values,flat.sort().values)
    assert not torch.equal(shuffled,flat)
    a=model(caption,lambda x,p:x*0,None)
    b=null(caption,lambda x,p:x*0,None)
    torch.testing.assert_close(a[0],b[0])
    assert (a[1]-b[1]).abs().max()>0

import torch
from lumen_studio.pair_relation import LearnedPairRelation


def test_center_and_trainable_relation():
    torch.manual_seed(111)
    reference=torch.randn(4,8,4,4)
    cond=torch.cat([reference.flatten(1),torch.randn_like(reference).flatten(1)],1)
    for null in (False,True):
        d=LearnedPairRelation(8,1.,shuffled=null)
        assert torch.equal(d(torch.zeros_like(reference),cond),torch.zeros(4))
        move=torch.randn_like(reference,requires_grad=True)
        d(move,cond).sum().backward()
        assert move.grad.abs().sum()>0
        for m in (d.encoder,d.relation):
            assert m[0].weight_orig.grad.abs().sum()>0
        assert torch.all(d.reference_order!=torch.arange(16))

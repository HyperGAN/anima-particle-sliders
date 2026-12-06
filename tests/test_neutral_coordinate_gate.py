import torch

from lumen_studio.coordinate_gate import CoordinateGate, simplex_projection


def test_sparse_support_and_matching_dense_local_sensitivity():
    point=torch.zeros(64,requires_grad=True)
    weights=torch.arange(64,dtype=torch.float32)
    sparse=64*simplex_projection(point)
    dense=64*(64*point).softmax(0)
    torch.testing.assert_close(sparse,dense)
    a=torch.autograd.grad(sparse@weights,point)[0]
    b=torch.autograd.grad(dense@weights,point)[0]
    torch.testing.assert_close(a,b)
    selected=simplex_projection(torch.tensor([2.,.1,.3,-.4]));torch.testing.assert_close(selected,torch.tensor([1.,0.,0.,0.]))


def test_shuffled_donor_features_are_independent_of_singleton_batching():
    torch.manual_seed(735)
    gate=CoordinateGate('factor-donor');gate.donors.normal_();caption=torch.randn(8,4,16)
    donors=gate.conditioner(caption)
    torch.testing.assert_close(donors,torch.cat([gate.conditioner(row[None]) for row in caption]))
    assert not torch.equal(donors,caption)


def test_factorial_changes_only_the_declared_head_features():
    from lumen_studio.coordinate_gate import CoordinateGate, SPLIT, REVERSE
    def zero_branch(query,particles):
        return torch.zeros_like(query)
    text=torch.randn(7,4,16,generator=torch.Generator().manual_seed(171))
    outputs={}
    for mode in ("factor-linear","factor-sparse",SPLIT,REVERSE):
        torch.manual_seed(231)
        model=CoordinateGate(mode)
        outputs[mode]=model(text,zero_branch,None)
    gain=lambda mode:outputs[mode][0]
    mask=lambda mode:outputs[mode][1]
    assert torch.equal(mask(SPLIT),mask("factor-linear"))
    assert torch.equal(gain(SPLIT),gain("factor-sparse"))
    assert torch.equal(mask(REVERSE),mask("factor-sparse"))
    assert torch.equal(gain(REVERSE),gain("factor-linear"))
    assert not torch.equal(mask(SPLIT),mask(REVERSE))
    assert not torch.equal(gain(SPLIT),gain(REVERSE))

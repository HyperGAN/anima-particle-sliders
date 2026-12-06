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

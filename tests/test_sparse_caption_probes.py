import torch
from lumen_studio.sparse_probes import CaptionProbes


def test_identity_at_matched_initialization_and_temperature():
    torch.manual_seed(741)
    sparse=CaptionProbes('sparse')
    torch.manual_seed(741)
    dense=CaptionProbes('dense')
    c=torch.randn(8,4,16)
    torch.testing.assert_close(sparse.features(c),dense.features(c))
    a,m=sparse(c,lambda q,p:q*0,None)
    b,n=dense(c,lambda q,p:q*0,None)
    torch.testing.assert_close(a,b)
    torch.testing.assert_close(m,n)
    m.square().sum().backward()
    assert sparse.probes.grad.abs().sum()>0
    sparse.set_step(511,512)
    assert sparse.temperature.item()==8
    assert sparse.weights().max(1).values.mean()>dense.weights().max(1).values.mean()


def test_shuffled_singleton_reproduces_batch():
    null=CaptionProbes('shuffle')
    c=torch.randn(3,4,16)
    torch.testing.assert_close(null.features(c[1:2]),null.features(c)[1:2])

import pytest
import torch

from lumen_studio.shared_displacement import CAPTION_PATHS
from lumen_studio.particles import ParticleAdapter
from lumen_studio.comparison import WinnerBranch
from types import SimpleNamespace


@pytest.mark.parametrize("arm,alpha", CAPTION_PATHS.items())
def test_routed_scale_persists_and_both_terms_receive_gradients(arm,alpha,tmp_path):
    torch.manual_seed(6113)
    network=torch.nn.Module()
    network.config=SimpleNamespace(text_embed_dim=16)
    slider=ParticleAdapter(network,winner=True,generator_variant=arm)
    branch=slider.branches[0]
    assert branch.alpha==slider.architecture["alpha"]==alpha
    with torch.no_grad():
        branch.up.weight.normal_(std=.01)
    normal=WinnerBranch(64,64,alpha=8)
    normal.load_state_dict(branch.state_dict())
    head=slider.field_blend
    routed=branch(head.query,slider.particles)
    torch.testing.assert_close(routed,normal(head.query,slider.particles)*(alpha/8),rtol=0,atol=0)
    caption=torch.randn(3,4,16)
    response,_=head(caption,branch,slider.particles)
    response.sum().backward()
    assert head.displacement.grad.abs().sum()>0
    assert slider.particles.grad.abs().sum()>0
    identity=dict(model="test",seed=6113)
    target=tmp_path/"slider.safetensors"
    slider.export(target,model_identity=identity,normalization={"response_scale":1.},manifest_hash="a"*64,step=1)
    restored=ParticleAdapter.for_export(network,target)
    restored.load_export(target,model_identity=identity)
    actual,_=restored.field_blend(caption,restored.branches[0],restored.particles)
    torch.testing.assert_close(actual,response,rtol=0,atol=0)

import pytest
import torch

from lumen_studio.shared_displacement import TOKEN_WEIGHTS
from lumen_studio.particles import ParticleAdapter
from types import SimpleNamespace


@pytest.mark.parametrize("arm",TOKEN_WEIGHTS)
def test_token_gain_is_normalized_and_roundtrips_without_a_grid(arm,tmp_path):
    torch.manual_seed(3817)
    model=torch.nn.Module()
    model.config=SimpleNamespace(text_embed_dim=16)
    slider=ParticleAdapter(model,winner=True,generator_variant=arm)
    head=slider.field_blend
    with torch.no_grad():
        if head.donor:
            head.donors.copy_(torch.randn_like(head.donors))
        head.displacement.fill_(.25)
    c=torch.randn(3,4,16)
    assert head.mask is None and head.mask_for(c).ndim==0
    torch.testing.assert_close(head.token_weights(c),torch.ones(3,4,1),rtol=0,atol=0)
    with torch.no_grad():
        head.key.copy_(torch.linspace(-.2,.2,16))
    weights=head.token_weights(c)
    torch.testing.assert_close(weights.mean(dim=1),torch.ones(3,1))
    assert weights.std()>.01
    if not head.donor:
        order=[2,0,3,1]
        torch.testing.assert_close(head.token_weights(c[:,order]),weights[:,order])
    expected,_=head(c,slider.branches[0],slider.particles)
    expected.square().mean().backward()
    assert head.key.grad.abs().max()>0
    path=tmp_path/"slider.safetensors"
    identity={"name":"toy"}
    slider.export(path,model_identity=identity,normalization={"response_scale":1.},manifest_hash="c"*64,step=2)
    restored=ParticleAdapter.for_export(model,path)
    restored.load_export(path,model_identity=identity)
    for i in range(len(c)):
        value,_=restored.field_blend(c[i:i+1],restored.branches[0],restored.particles)
        torch.testing.assert_close(value,expected[i:i+1])

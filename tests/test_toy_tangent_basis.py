from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research/paired-transfer"))
from lumen_studio.tangent_basis import COUNT,DOSE,SpatialTangent,directions
from lumen_studio.shared_displacement import SharedCaptionDisplacement
from tangent_preflight import projection
from toy import runtime, scenes, VARIATION
from lumen_studio.particles import ParticleAdapter


def test_dictionary_is_orthogonal_and_independent_of_construction_rng():
    torch.manual_seed(1234)
    simple=SharedCaptionDisplacement()
    after=torch.get_rng_state()
    torch.manual_seed(1234)
    basis=SpatialTangent("tangent-spatial")
    assert torch.equal(torch.get_rng_state(),after)
    for k,v in simple.state_dict().items():
        assert torch.equal(basis.state_dict()[k],v)
    d=directions().flatten(1)
    torch.testing.assert_close(d@d.T,torch.eye(COUNT))
    assert torch.count_nonzero(basis.coefficient_head.weight)==0


def test_projection_distinguishes_tied_and_local_and_handles_duplicate_directions():
    b=torch.ones(1,4,1,1,1,2)
    y=torch.tensor([1.,-1.]).view(1,1,1,1,2)
    p=projection(b,y)
    assert abs(p["per_site"]-p["total"])<1e-8 and p["tied"]<1e-8


def test_native_mixer_zero_init_direction_specific_gradients_and_batched_captions():
    rt=runtime(17,"cpu")
    x,c,*_=scenes(28,3,rt.device)
    try:
        with torch.no_grad():
            base=rt.predict(x,650.,c)
            original=torch.stack([rt.predict(x,650.,c+DOSE*u)-base for u in directions()],1)
        assert original.square().sum()>0
        blocks=[]
        for mode in ("tangent-spatial","tangent-tied"):
            torch.manual_seed(941)
            adapter=ParticleAdapter(rt.transformer,winner=True,generator_variant=mode)
            rt.mixer.add(mode,adapter)
            with rt.mixer.scales({mode:1.}):
                actual=rt.predict(x,650.,c)
                assert torch.equal(actual,base)
                loss=(actual*original[:,0]*torch.arange(16).reshape(1,1,1,4,4)).sum()
                loss.backward()
            grad=adapter.field_blend.coefficient_head.bias.grad.reshape(COUNT,16)
            assert grad.norm()>0 and adapter.field_blend.mask[-1].weight.grad.norm()==0
            blocks.append(grad.detach().clone())
            with torch.no_grad():
                adapter.field_blend.coefficient_head.bias[:16].fill_(1.)
                with rt.mixer.scales({mode:1.}):
                    measured=rt.predict(x,650.,c)
                assert torch.equal(measured,(base+original[:,0]).to(rt.dtype).float())
        assert not torch.equal(blocks[0],blocks[0][:,:1].expand_as(blocks[0]))
        torch.testing.assert_close(blocks[1],blocks[0].mean(1,keepdim=True).expand_as(blocks[0]))
    finally:
        rt.mixer.close()

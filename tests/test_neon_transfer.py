from pathlib import Path
import torch

from lumen_studio.comparison import PairedFormCritic, WinnerBranch

def test_neighborhood_critic_and_mismatched_neutral():
    torch.manual_seed(765)
    candidate, neutral, reference = torch.randn(3, 2, 4, 4, 4)
    spatial = PairedFormCritic(4, 1., spectral_norm=True, spatial=True).eval()
    # A simultaneous permutation of all sites preserves the pointwise multiset.
    # Mixing the tile memberships should change the spatial encoder's score.
    order = torch.tensor([0, 2, 1, 3])
    assert not torch.allclose(spatial.psi(candidate,neutral),
                              spatial.psi(candidate[:,:,order,:],neutral[:,:,order,:]))
    normal = PairedFormCritic(4, 1., spectral_norm=True).eval()
    control = PairedFormCritic(4, 1., spectral_norm=True, shuffle_neutral=True).eval()
    control.load_state_dict(normal.state_dict())
    cond = torch.cat([reference.flatten(1), neutral.flatten(1)],1)
    mixed = torch.cat([reference.flatten(1), neutral.roll(1,0).flatten(1)],1)
    torch.testing.assert_close(control(candidate-reference,cond),normal(candidate-reference,mixed))

def test_router_input_normalization_and_strength():
    torch.manual_seed(455)
    x=torch.randn(2,6,12)
    z=torch.randn(256,4)
    branch=WinnerBranch(12,12,stabilized=True)
    torch.nn.init.normal_(branch.up.weight)
    down=branch.down(x)
    normalized=torch.nn.functional.layer_norm(down,(16,))
    q=branch.routed.router[1](normalized)
    weights=(q@z.T/2).softmax(-1)
    expected=branch.up(branch.routed.net(torch.cat((down,weights@z),dim=-1)))
    torch.testing.assert_close(branch(x,z),expected)

def test_scale_and_router_can_be_varied_independently():
    x=torch.randn(2,6,12)
    z=torch.randn(256,4)
    def build(**kwargs):
        torch.manual_seed(911)
        branch=WinnerBranch(12,12,**kwargs)
        torch.nn.init.normal_(branch.up.weight)
        return branch
    base=build()
    scale=build(alpha=16)
    router=build(normalize_router=True)
    combined=build(stabilized=True)
    torch.testing.assert_close(scale(x,z),2*base(x,z))
    torch.testing.assert_close(combined(x,z),2*router(x,z))
    assert not torch.allclose(router(x,z),base(x,z))

def test_studio_recipe_opens_isolated_router_without_changing_legacy_baseline():
    import pytest
    from lumen_studio.paired_profile import options
    receipt=dict(schema="anima-paired-challenger-v2", toy_decision_sha256="c"*64,
                 recipe=dict(sigma=.15,width=128,coordinates="absolute",trial="router"))
    assert options(receipt)==dict(paired_spectral_norm=True,sigma=.15,pair_width=128,
                                  pair_coordinates="absolute",pair_trial="router")
    assert 'pair_trial' not in options()
    with pytest.raises(ValueError):
        options(dict(receipt,recipe=dict(receipt['recipe'],trial='shuffle')))

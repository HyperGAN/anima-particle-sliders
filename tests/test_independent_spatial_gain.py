import torch

from lumen_studio.coordinate_gate import CoordinateGate, SEPARATE_MIX, SEPARATE_DONOR, SHARED_MIX


def setup(mode):
    torch.manual_seed(351)
    return CoordinateGate(mode)


def branch(query,_):
    return torch.zeros_like(query)


def test_shared_and_separate_match_forward_and_rng_at_initialization():
    text=torch.randn(5,4,16)
    shared=setup(SHARED_MIX)
    rng=torch.get_rng_state()
    separate=setup(SEPARATE_MIX)
    assert torch.equal(torch.get_rng_state(),rng)
    for a,b in zip(shared(text,branch,None),separate(text,branch,None)):
        torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_decoupled_features_change_only_their_assigned_head():
    text=torch.randn(6,4,16)
    separate=setup(SEPARATE_MIX)
    with torch.no_grad():
        separate.mask.weight.normal_(std=.02)
        original=separate(text,branch,None)
        separate.gain_importance[3]=1.
        changed=separate(text,branch,None)
        assert not torch.allclose(changed[0],original[0])
        torch.testing.assert_close(changed[1],original[1],rtol=0,atol=0)
        separate.importance[17]=1.
        again=separate(text,branch,None)
        torch.testing.assert_close(again[0],changed[0],rtol=0,atol=0)
        assert not torch.allclose(again[1],changed[1])
        torch.testing.assert_close(again[1].flatten(1).mean(1),torch.ones(len(text)))


def test_donor_conditions_both_heads_on_same_unrelated_bank():
    text=torch.randn(7,4,16)
    separate=setup(SEPARATE_MIX); donor=setup(SEPARATE_DONOR)
    with torch.no_grad():
        donor.donors.normal_()
        separate.mask.weight.normal_(std=.02)
        donor.mask.weight.copy_(separate.mask.weight)
    expected=separate(donor.conditioner(text),branch,None)
    for a,b in zip(expected,donor(text,branch,None)):
        torch.testing.assert_close(a,b)

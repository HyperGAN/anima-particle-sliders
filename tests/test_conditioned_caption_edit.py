import torch

from lumen_studio.coordinate_gate import CAPTION_MAPS, CoordinateGate, SIMPLEX_MIX


def test_all_maps_keep_same_physical_caption_and_routing_at_start():
    caption = torch.randn(7,4,16)
    def zero(q,p):
        return torch.zeros_like(q)
    torch.manual_seed(412)
    base = CoordinateGate(SIMPLEX_MIX)
    expected = base(caption,zero,None)
    for mode in CAPTION_MAPS:
        torch.manual_seed(412)
        gate = CoordinateGate(mode)
        with torch.no_grad():
            gate.caption_map.copy_(torch.randn(64,64))
        out = gate(caption,zero,None)
        assert all(torch.equal(a,b) for a,b in zip(out,expected))


def test_same_transform_applies_to_direct_and_routed_edit_and_survives_state_reload():
    gate = CoordinateGate("caption-neutral")
    with torch.no_grad():
        gate.caption_map.copy_(torch.diag(torch.linspace(.2,2.,64)))
        gate.displacement.add_(.5)
    residual=torch.randn(1,64,requires_grad=True)
    def branch(q,p): return residual
    delta=gate.shared_edit(branch,None)
    expected=gate.edit_anchor.flatten()+gate.caption_map@(gate.displacement.flatten()-gate.edit_anchor.flatten()+residual[0])
    torch.testing.assert_close(delta.flatten(),expected)
    direct,routed=torch.autograd.grad(delta.sum(),(gate.displacement,residual))
    torch.testing.assert_close(direct.flatten(),routed.flatten())
    copied=CoordinateGate("caption-neutral")
    copied.load_state_dict(gate.state_dict())
    torch.testing.assert_close(copied.shared_edit(branch,None),delta)

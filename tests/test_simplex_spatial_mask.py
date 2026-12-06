import torch

from lumen_studio.coordinate_gate import CoordinateGate, SIMPLEX_MIX, UNIFORM_MIX


def test_uniform_initialization_has_nonzero_centered_location_gradients():
    gate = CoordinateGate(SIMPLEX_MIX)
    logits = torch.zeros(2,4,4, requires_grad=True)
    masks = gate.spatial_allocation(logits, torch.randn(2,64))
    torch.testing.assert_close(masks, torch.ones_like(masks))
    grad, = torch.autograd.grad(masks[0,1,2], logits)
    assert grad[0,1,2] > .4 and grad[0,1,3] < 0
    torch.testing.assert_close(grad[0].sum(), torch.tensor(0.), atol=1e-6, rtol=0)
    assert torch.count_nonzero(grad[1]) == 0


def test_mass_conservation_exact_uniform_control_and_placement_capacity():
    gate = CoordinateGate(SIMPLEX_MIX)
    dummy = CoordinateGate(UNIFORM_MIX)
    with torch.no_grad():
        gate.mixture_bias.fill_(20)
    text = torch.randn(2,64)
    latent_row = torch.tensor([[10.,10.,-10.,-10.], [0.,0.,0.,0.]])
    latent_col = torch.tensor([[-10.,-10.,10.,10.], [0.,0.,0.,0.]])
    logits = latent_row[:,:,None] + latent_col[:,None,:]
    masks = gate.spatial_allocation(logits,text)
    assert masks[0,:2,2:].min() > 3.999
    assert masks[0,2:,:].max() < 1e-6
    torch.testing.assert_close(masks.mean((1,2)), torch.ones(2))
    torch.testing.assert_close(masks[1], torch.ones(4,4))
    torch.testing.assert_close(dummy.spatial_allocation(logits,text),torch.ones_like(masks))


def test_common_initial_edit_and_identical_random_number_consumption():
    text = torch.randn(5,4,16)
    def branch(query, particles):
        return torch.zeros_like(query)
    by_mode = {}
    for mode in ("factor-linear", SIMPLEX_MIX, UNIFORM_MIX):
        torch.manual_seed(931)
        gate = CoordinateGate(mode)
        by_mode[mode] = (*gate(text,branch,None), torch.randn(3))
    for mode in (SIMPLEX_MIX, UNIFORM_MIX):
        torch.testing.assert_close(by_mode[mode][0],by_mode["factor-linear"][0])
        torch.testing.assert_close(by_mode[mode][1],torch.ones_like(by_mode[mode][1]))
        torch.testing.assert_close(by_mode[mode][2],by_mode["factor-linear"][2])


def test_every_registered_uniform_control_parameter_contributes_to_response():
    gate = CoordinateGate(UNIFORM_MIX)
    edit, mask = gate(torch.randn(4,4,16), lambda query, _: torch.zeros_like(query), None)
    gradients = torch.autograd.grad(edit.sum() * mask.sum(), list(gate.parameters()), allow_unused=True)
    assert all(grad is not None for grad in gradients)

import torch

from lumen_studio.coordinate_gate import CoordinateGate, CONJUNCTION, CONJUNCTION_PERMUTED, spatial_mask


def test_matches_native_value_and_both_derivatives_at_zero():
    row = torch.zeros(1,4,requires_grad=True)
    col = torch.zeros(1,4,requires_grad=True)
    values = []
    for flag in (False,True):
        cell = spatial_mask(row,col,flag)[0,1,3]
        values.append((cell,*torch.autograd.grad(cell,(row,col))))
    for old,new in zip(*values):
        torch.testing.assert_close(new,old)
    assert values[1][0] == .5 and values[1][1][0,1] == .25


def test_one_axis_cannot_compensate_for_a_wrong_sign_on_the_other():
    row=torch.tensor([[20., -20.]])
    col=torch.tensor([[-10., 10.]])
    assert spatial_mask(row,col,False)[0,0,0] > .99
    actual=spatial_mask(row,col,True)
    assert actual[0,0,0] < .001 and actual[0,0,1] > 1.99


def test_same_generator_parameters_and_fixed_derangement():
    text=torch.randn(8,4,16)
    def branch(x,_):return torch.zeros_like(x)
    gates={}
    for name in ("factor-linear",CONJUNCTION,CONJUNCTION_PERMUTED):
        torch.manual_seed(7317)
        gates[name]=CoordinateGate(name)
    old=gates["factor-linear"]
    for name in (CONJUNCTION,CONJUNCTION_PERMUTED):
        for (a,ap),(b,bp) in zip(old.named_parameters(),gates[name].named_parameters(),strict=True):
            assert a==b
            torch.testing.assert_close(ap,bp)
    torch.testing.assert_close(old(text,branch,None)[0],gates[CONJUNCTION](text,branch,None)[0])
    control=gates[CONJUNCTION_PERMUTED]
    state=torch.get_rng_state()
    control.configure_site_order(7317)
    assert torch.equal(state,torch.get_rng_state())
    order=control.site_order
    assert torch.all(order != torch.arange(16)) and len(set(order.tolist())) == 16
    m=gates[CONJUNCTION](text,branch,None)[1]
    torch.testing.assert_close(control(text,branch,None)[1],m.flatten(1)[:,order].reshape_as(m))
    reloaded=CoordinateGate(CONJUNCTION_PERMUTED)
    reloaded.load_state_dict(control.state_dict())
    torch.testing.assert_close(reloaded(text,branch,None)[1],control(text,branch,None)[1])

import torch

from lumen_studio.toy_step_budget import PROFILES, initialize_displacement


def test_independent_displacement_draw_has_identical_host_rng_and_variants():
    before = torch.get_rng_state().clone()
    seen = []
    for _ in PROFILES:
        parameter = torch.nn.Parameter(torch.zeros(4,16))
        initialize_displacement(parameter,33119)
        assert torch.equal(torch.get_rng_state(),before)
        assert .03 < parameter.std().item() < .07
        seen.append(parameter.detach().clone())
    assert all(torch.equal(x,seen[0]) for x in seen)

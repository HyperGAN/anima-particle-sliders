import math
from pathlib import Path
import json

import pytest
import torch

from lumen_studio.comparison import V2
from lumen_studio.edit_coordinate_critic import EditCoordinateCritic
from lumen_studio.paired_profile import fit_rates, options
from lumen_studio.particles import ParticleAdapter
from lumen_studio.response_noise import PROFILE, SCALAR_PROFILE, SharedCaptionEdit
from lumen_studio_scoped import open_inference, open_training
from test_explicit_scoped import arguments, cache_fixture, runtime_fixture


@pytest.mark.parametrize("name,profile,factor", [("units-noise-only",PROFILE,1),
                        ("caption-scalar-2x",SCALAR_PROFILE,2),("caption-scalar-4x",SCALAR_PROFILE,4)])
def test_native_steps_matched_noise_resume_and_reopen(tmp_path,name,profile,factor):
    rt = runtime_fixture()
    cache = cache_fixture(tmp_path/"cache", rt)
    recipe = json.loads((Path(__file__).parents[1]/"research/paired-transfer"/(name+".json")).read_text())
    args = arguments(rt, cache, tmp_path/"fresh") | dict(architecture=V2, preset="unified_v17") | options(recipe)
    from lumen_studio.study.training import resolve_rates
    rates=fit_rates(dict(g=.00075,d=.009,particle=.03),recipe)
    assert rates == dict(g=.00075*factor,d=.009,particle=.03)
    args.update(lr=rates["g"],d_lr_mult=rates["d"]/rates["g"],prior_lr_mult=rates["particle"]/rates["g"])
    owner = open_training(**args)
    try:
        assert owner.options["generator_profile"] == profile
        resolve_rates(owner.game, rates)
        if profile == SCALAR_PROFILE:
            assert owner.adapter.spatial.mask is None
            assert owner.options["geometry"]["spatial_mask"] is False
        assert type(owner.game.critic) is EditCoordinateCritic
        assert math.isclose(owner.game.sigma, .1, rel_tol=.003)
        assert owner.game.response_scale == 1.
        assert owner.game.recipe.ema_decay == 0
        for i in (1,2):
            metrics = owner.update()
            assert metrics["step"] == i and math.isfinite(metrics["g_loss"])
        raw = owner.export(tmp_path/"updated.safetensors")
        full = owner.save()
        assert owner.adapter.spatial.displacement.abs().max() > 0
    finally:
        owner.close()
    resumed = open_training(**(args | dict(mode="resume", directory=tmp_path/"resume", resume=full)))
    try:
        assert resumed.update()["step"] == 3
    finally:
        resumed.close()
    inference = open_inference(rt, "finalform", raw=raw)
    try:
        assert inference.adapter.architecture["generator"] == profile
    finally:
        inference.close()
    from lumen_studio.particle_merge import load_for_runtime
    restored = load_for_runtime(rt, raw.path)
    assert restored.names == []


def test_four_bins_equal_toy_law_and_padding_preserves_real_tokens():
    gate = SharedCaptionEdit(16)
    with torch.no_grad():
        gate.displacement.normal_()
        gate.mask[-1].weight.normal_()
        gate.gate[-1].weight.normal_(std=.01)
    tokens = torch.randn(3,4,16)
    branch = lambda query, p: torch.zeros_like(query)
    edit, mask = gate(tokens, (4,4), branch, None)
    flat = tokens.flatten(1)
    torch.testing.assert_close(edit, gate.gate(flat).exp()[:,:,None] * gate.displacement)
    torch.testing.assert_close(mask, gate.mask(flat).sigmoid().reshape(-1,1,1,4,4))
    padded = torch.nn.functional.pad(tokens, (0,0,0,5))
    pe, pm = gate(padded, (5,8), branch, None)
    torch.testing.assert_close(pe[:,:4], edit)
    assert pe[:,4:].count_nonzero() == 0 and pm.shape == (3,1,1,5,8)

def test_scalar_gain_is_one_number_for_any_native_field_shape():
    gate = SharedCaptionEdit(16,scalar_gain=True)
    with torch.no_grad():
        gate.log_amplitude.fill_(.7)
    tokens = torch.randn(3,4,16)
    branch = lambda query, particles: torch.zeros_like(query)
    edit, gain = gate(tokens,(4,4),branch,None)
    padded = torch.nn.functional.pad(tokens,(0,0,0,4))
    other, same_gain = gate(padded,(7,13),branch,None)
    assert gain.ndim == 0 and gate.mask is None
    torch.testing.assert_close(gain,torch.tensor(.5 * math.exp(.7)))
    torch.testing.assert_close(gain,same_gain)
    torch.testing.assert_close(edit,other[:,:4])

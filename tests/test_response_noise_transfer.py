import math
from pathlib import Path
import json

import torch

from lumen_studio.comparison import V2
from lumen_studio.edit_coordinate_critic import EditCoordinateCritic
from lumen_studio.paired_profile import options
from lumen_studio.particles import ParticleAdapter
from lumen_studio.response_noise import PROFILE, SharedCaptionEdit
from lumen_studio_scoped import open_inference, open_training
from test_explicit_scoped import arguments, cache_fixture, runtime_fixture


def test_native_steps_matched_noise_resume_and_reopen(tmp_path):
    rt = runtime_fixture()
    cache = cache_fixture(tmp_path/"cache", rt)
    recipe = json.loads((Path(__file__).parents[1]/"research/paired-transfer/units-noise-only.json").read_text())
    args = arguments(rt, cache, tmp_path/"fresh") | dict(architecture=V2, preset="unified_v17") | options(recipe)
    owner = open_training(**args)
    try:
        assert owner.options["generator_profile"] == PROFILE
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
        assert inference.adapter.architecture["generator"] == PROFILE
    finally:
        inference.close()
    restored = ParticleAdapter.for_export(rt.transformer, raw.path)
    restored.load_export(raw.path, model_identity=rt.identity)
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

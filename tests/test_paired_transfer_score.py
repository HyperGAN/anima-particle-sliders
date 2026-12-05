"""The benchmark must penalize collateral scene changes even for a perfect edit component."""
from pathlib import Path

import pytest
import torch


def test_effect_primary_and_small_collateral_discount(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"research/paired-transfer"))
    from toy import scene_scores

    off = torch.zeros(4, 2)
    target = torch.tensor([[1., 0.]]).repeat(4, 1)
    assert scene_scores(off, target, target)[0].mean() == 1
    assert scene_scores(off, target, off)[0].sum() == 0
    assert scene_scores(off, target, 2*target)[0].sum() == 0
    on = target.clone()
    on[:, 1] = 1.
    measured,effect,match=scene_scores(off,target,on)
    torch.testing.assert_close(measured,torch.full_like(measured,.95))
    assert effect.mean() == 1 and match.mean() == .5


def test_measured_recipe_and_incumbent_settings():
    from lumen_studio.paired_profile import options
    assert options() == dict(sigma=.15, pair_width=128, pair_coordinates="absolute", paired_spectral_norm=True)
    receipt = dict(schema="anima-paired-challenger-v1", toy_decision_sha256="b"*64,
                   recipe=dict(sigma=.075, width=64, coordinates="edit"))
    assert options(receipt) == dict(sigma=.075, pair_width=64, pair_coordinates="edit", paired_spectral_norm=True)
    for invalid in (dict(toy_decision_sha256=""), dict(recipe=dict(receipt["recipe"], sigma=float("nan")))):
        with pytest.raises(ValueError):
            options(receipt | invalid)


def test_position_router_is_neutral_at_init_and_can_distinguish_identical_sites():
    from copy import deepcopy
    from lumen_studio.comparison import SequenceRouter
    torch.manual_seed(41)
    original = torch.nn.Sequential(torch.nn.Linear(16, 8))
    position = SequenceRouter(deepcopy(original), position_code=True)
    for shape in ((12,16), (2,5,16)):
        repeated = torch.ones(shape)
        torch.testing.assert_close(position(repeated), original(repeated))
    with torch.no_grad():
        position.network[0].weight[0,-4] = 1
    v = position(torch.ones(2,5,16))
    torch.testing.assert_close(v[:, -1, 0] - v[:, 0, 0], torch.tensor([2.,2.]))


def test_direction_and_oracle_scaling_are_evaluation_only(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'research/paired-transfer'))
    from effect_trials import response_diagnostics
    off = torch.zeros(2,1,1,1,2)
    target = off.clone()
    target[...,0] = 1
    on = target.clone()
    on[0] *= 2
    on[1] *= -1
    stats = response_diagnostics(off,target,on,target)
    assert stats['mean_cosine'] == 0 and stats['nonpositive_fraction'] == .5
    assert stats['norm_ratio_std'] == .5
    assert stats['per_scene_oracle_gain_score'] == 50.
    assert stats['output_energy_in_region'] == 1.

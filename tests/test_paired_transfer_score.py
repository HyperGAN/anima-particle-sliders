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

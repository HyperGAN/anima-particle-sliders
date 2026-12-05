"""The benchmark must penalize collateral scene changes even for a perfect edit component."""
from pathlib import Path

import pytest
import torch


def test_transfer_score_anchors_and_weakest_family(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"research/paired-transfer"))
    from toy import grade, scene_scores

    families = torch.arange(4)
    off = torch.zeros(4, 2)
    target = torch.tensor([[1., 0.]]).repeat(4, 1)
    assert grade(off, target, target, families)[0] == 100.
    assert grade(off, target, off, families)[0] == 0.
    on = target.clone()
    on[-1, 1] = 1.
    assert grade(off, target, on, families)[0] == 50.
    assert scene_scores(off, target, 2 * target).sum() == 0

def test_measured_recipe_and_incumbent_settings():
    from lumen_studio.paired_profile import options
    assert options() == dict(sigma=.15, pair_width=128, pair_coordinates="absolute", paired_spectral_norm=True)
    receipt = dict(schema="anima-paired-challenger-v1", toy_decision_sha256="b"*64,
                   recipe=dict(sigma=.075, width=64, coordinates="edit"))
    assert options(receipt) == dict(sigma=.075, pair_width=64, pair_coordinates="edit", paired_spectral_norm=True)
    for invalid in (dict(toy_decision_sha256=""), dict(recipe=dict(receipt["recipe"], sigma=float("nan")))):
        with pytest.raises(ValueError):
            options(receipt | invalid)

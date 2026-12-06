from pathlib import Path

import numpy as np


def test_learns_hidden_quadratic_and_rejects_unrelated_scenes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'research/paired-transfer'))
    from gain_regression import nested_gate, predict_gate

    rng = np.random.default_rng(271)
    train, held = rng.normal(size=(80, 14)), rng.normal(size=(128, 14))

    def magnitude(x):
        return 0.8 * x[:, 7] ** 2 - 0.45 * x[:, 11]

    values = magnitude(train)
    model, oof = nested_gate(train, values, 91)
    null, _ = nested_gate(train, rng.permutation(values), 91)
    assert np.corrcoef(values, oof)[0, 1] > 0.95
    assert np.corrcoef(magnitude(held), predict_gate(model, held))[0, 1] > 0.95
    assert abs(np.corrcoef(magnitude(held), predict_gate(null, held))[0, 1]) < 0.45


def test_fixed_gain_is_constant_on_unseen_inputs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'research/paired-transfer'))
    from gain_regression import nested_gate, predict_gate

    rng = np.random.default_rng(701)
    model, oof = nested_gate(rng.normal(size=(64, 9)), np.full(64, 0.25), 85)
    np.testing.assert_allclose(oof, 0.25)
    np.testing.assert_allclose(predict_gate(model, rng.normal(size=(8, 9))), 0.25)

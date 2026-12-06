import torch
import pytest
from caption_field_choice import caption_basis, fold_error, sufficient_stats


def test_caption_coordinates_map_to_correct_output_order():
    rng = torch.Generator().manual_seed(8)
    weights = torch.randn(64, 128, generator=rng)
    class LinearRuntime:
        device = "cpu"
        def predict(self, latent, time, text):
            return latent + (text.flatten(1) @ weights).reshape(-1, 8, 1, 4, 4)
    row = dict(embedding=torch.randn(1, 4, 16, generator=rng), latent=torch.randn(1, 8, 1, 4, 4, generator=rng), timestep=2)
    torch.testing.assert_close(caption_basis(LinearRuntime(), row), weights.T.double(), atol=2.e-5, rtol=2.e-5)


def test_error_is_computed_outside_the_training_fold():
    x = torch.eye(3, dtype=torch.double)
    a, b = sufficient_stats(x, x[:, :1]), sufficient_stats(x, -x[:, :1])
    assert fold_error(a, a) < 1.e-6
    assert fold_error(a, b) == pytest.approx(4., abs=.001)

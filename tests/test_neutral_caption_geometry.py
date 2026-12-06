from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/paired-transfer"))
from neutral_caption_geometry import DAMPING, build_maps, gram, local_norms


def test_dense_and_scrambled_maps_have_identical_spectra():
    G = torch.tensor([[4., 1.], [1., 1.]], dtype=torch.float64)
    modes, _ = build_maps(G, 234)
    I = torch.eye(2, dtype=torch.float64)
    scaled = G * 2 / G.trace() + DAMPING * I
    torch.testing.assert_close(modes["neutral"] @ scaled @ modes["neutral"], I)
    torch.testing.assert_close(torch.linalg.eigvalsh(modes["neutral"]),
                               torch.linalg.eigvalsh(modes["misoriented"]))
    assert not torch.allclose(modes["neutral"], modes["misoriented"])
    torch.testing.assert_close(local_norms(I, G), G.diag().sqrt())


def test_derivative_gram_matches_known_native_jacobian():
    weight = torch.tensor([[1., 2., 3.], [-3., 1., 0.]])

    class LinearResponse:
        def predict(self, state, time, captions):
            return captions.flatten(1) @ weight.T

    caption = torch.randn(11, 1, 3)
    actual = gram(LinearResponse(), [torch.zeros(11, 1)] * 4, caption)
    torch.testing.assert_close(actual, (weight.T @ weight / 2).double())

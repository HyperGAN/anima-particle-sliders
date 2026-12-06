from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/paired-transfer"))
from spatial_mixture_replay import routing_mask


def test_routing_ablation_preserves_mass_and_only_scales_learned_contrast():
    logits = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3) / 3
    weights = torch.tensor([0., .75])
    pure = routing_mask(logits, weights, 1.2, "pure", 1)
    flat = routing_mask(logits, weights, 1.2, "flat", 4)
    learned = routing_mask(logits, weights, 1.2, "learned", 1)
    hot = routing_mask(logits, weights, 1.2, "pure", 4)
    torch.testing.assert_close(flat, torch.ones_like(logits))
    torch.testing.assert_close(pure.mean((1, 2)), torch.ones(2))
    torch.testing.assert_close(learned, flat + weights[:, None, None] * (pure-flat))
    assert (hot.flatten(1).max(1).values > pure.flatten(1).max(1).values).all()

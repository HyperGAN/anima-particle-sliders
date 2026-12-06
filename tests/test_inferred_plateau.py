from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/paired-transfer"))
from inferred_plateau import peak_interval, plateau_masks


def test_interval_excludes_disconnected_high_sites_and_varies_in_length():
    logits = torch.tensor([[3., -4., 2.8, 2.9], [0., 0., 0., 0.], [0., 3., 3., 0.]])
    assert peak_interval(logits, .5).tolist() == [[True, False, False, False],
        [True, True, True, True], [False, True, True, False]]


def test_unstructured_control_matches_cardinality_and_mass():
    row = torch.tensor([[3., -4., 2.9, 2.8], [0., 0., 0., 0.]])
    col = torch.tensor([[2., 1.5, 0., 0.], [0., 0., 0., 0.]])
    result = plateau_masks(row[:,:,None] + col[:,None,:], .5)
    contiguous, free = result["interval"], result["topk"]
    torch.testing.assert_close((contiguous > 0).sum((1,2)), (free > 0).sum((1,2)))
    torch.testing.assert_close(contiguous.mean((1,2)), torch.ones(2))
    torch.testing.assert_close(free.mean((1,2)), torch.ones(2))
    assert (contiguous[0] != free[0]).any()
    assert (contiguous[1] == 1).all()

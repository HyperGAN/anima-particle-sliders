import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/paired-transfer"))
from spatial_feature_pruning import DRAWS, supports


def test_adaptive_prefix_matches_sham_sizes_and_excludes_inactive_features():
    # Reorder the columns so neither their indices nor a fixed support size identifies them.
    mass = torch.tensor([.2, 0., .6, .05, .15, 0.])
    result = supports(mass, 173)
    ranked = result["ranked"]
    assert ranked[0] == [2]
    assert ranked[-1] == [2,0,4,3]
    for i in range(DRAWS):
        sham = result[f"random-{i}"]
        assert [len(s) for s in sham] == [len(s) for s in ranked]
        assert all(set(sham[j]) <= set(sham[j+1]) for j in range(len(sham)-1))
        assert set(sham[-1]) == set(ranked[-1])
    assert result == supports(mass, 173)

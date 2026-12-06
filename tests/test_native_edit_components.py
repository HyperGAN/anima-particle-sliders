from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/paired-transfer"))
from native_edit_components import matched_direction


def test_direction_replacement_preserves_per_scene_norm_and_sign():
    source = torch.tensor([[[0., -2.]], [[3., 4.]]])
    original = torch.tensor([[[3., 4.]], [[0., 10.]]])
    torch.testing.assert_close(matched_direction(source, original), torch.tensor([[[0., -5.]], [[6., 8.]]]))


def test_shared_random_unit_direction_scales_to_each_scene():
    axis = torch.tensor([[[0., -2.]]])
    original = torch.tensor([[[3., 4.]], [[0., 10.]], [[0., 0.]]])
    torch.testing.assert_close(matched_direction(axis, original), torch.tensor([[[0., -5.]], [[0., -10.]], [[0., 0.]]]))

from pathlib import Path

import numpy as np
import torch


def test_quadrant_utility_orders_sites_and_removes_scene_gain(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'research/paired-transfer'))
    from archived_mask_credit import mask_labels, quadrant_sum

    masks = torch.zeros(4, 1, 1, 4, 4)
    for q in range(4):
        y, x = divmod(q, 2)
        masks[q, :, :, 2*y:2*y+2, 2*x:2*x+2] = 2
    logits = quadrant_sum(masks)
    torch.testing.assert_close(logits, 8 * torch.eye(4))
    labels, z = mask_labels(logits)
    shifted, normalized = mask_labels(logits*3+17)
    np.testing.assert_array_equal(labels, np.arange(4))
    np.testing.assert_array_equal(labels, shifted)
    np.testing.assert_allclose(z, normalized, rtol=1e-6)

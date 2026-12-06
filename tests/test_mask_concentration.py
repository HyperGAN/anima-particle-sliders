from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research/paired-transfer"))
from mask_concentration import sharpen


def test_concentration_preserves_each_scene_mass_and_order():
    masks=torch.rand(6,1,1,4,4,generator=torch.Generator().manual_seed(42))+.02
    assert sharpen(masks,1) is masks
    for t in [2,4,8]:
        result=sharpen(masks,t)
        torch.testing.assert_close(result.flatten(1).sum(1),masks.flatten(1).sum(1))
        assert torch.equal(result.flatten(1).argmax(1),masks.flatten(1).argmax(1))
        assert torch.all(result.flatten(1).amax(1)>masks.flatten(1).amax(1))
    ones=torch.ones_like(masks)
    assert torch.equal(sharpen(ones,8),ones)

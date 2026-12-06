"""Data-independent caption directions used by the additive spatial toy adapter."""
import torch

COUNT = 4
DOSE = .5
BASIS_SEED = 12791


def directions():
    generator = torch.Generator().manual_seed(BASIS_SEED)
    matrix = torch.randn(64, COUNT, generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(matrix, mode="reduced")
    return (q * r.diagonal().sign()).T.contiguous().reshape(COUNT,4,16).float()

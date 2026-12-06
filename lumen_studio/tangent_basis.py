"""Data-independent caption directions used by the additive spatial toy adapter."""
import torch
from torch import nn
from .shared_displacement import SharedCaptionDisplacement

COUNT = 4
DOSE = .5
BASIS_SEED = 12791


def directions():
    generator = torch.Generator().manual_seed(BASIS_SEED)
    matrix = torch.randn(64, COUNT, generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(matrix, mode="reduced")
    return (q * r.diagonal().sign()).T.contiguous().reshape(COUNT,4,16).float()

MODES = ("tangent-spatial", "tangent-tied")
FORMATS = {m: f"anima-toy-native-{m}-v1" for m in MODES}


class SpatialTangent(SharedCaptionDisplacement):
    """Learn how much of each fixed native response to add using neutral captions alone."""
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown native basis generator")
        self.mode = mode
        self.register_buffer("directions", directions())
        # Both controls have the same initial weights and parameter count.
        with torch.random.fork_rng(devices=[]):
            self.coefficient_head = nn.Linear(64,COUNT*16)
        nn.init.zeros_(self.coefficient_head.weight)
        nn.init.zeros_(self.coefficient_head.bias)

    def coefficients(self, caption):
        weights = self.coefficient_head(caption.float().flatten(1)).reshape(-1,COUNT,1,1,4,4)
        if self.mode == "tangent-tied":
            return weights.mean((-2,-1),keepdim=True).expand_as(weights)
        return weights

    def additive(self, caption, strength, base, predict):
        with torch.no_grad():
            # K independent copies of the same scenes and timestep, in direction-major order.
            probes = caption[None] + (strength*DOSE)*self.directions[:,None]
            output = predict(probes.flatten(0,1),copies=COUNT)
            basis = output.reshape(COUNT,*base.shape).transpose(0,1)-base[:,None]
        return (basis*self.coefficients(caption)).sum(1)

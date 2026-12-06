"""Native Anima port of the toy's shared displacement and training-field noise recipe."""
import math

import torch
from torch import nn
from torch.nn import functional as F

PROFILE = "units-noise-only"
FORMAT = "anima-turbo-shared-caption-field-v1"
SCALAR_PROFILE = "caption-scalar-gain"
SCALAR_FORMAT = "anima-turbo-shared-caption-scalar-v1"
BINS = 4


def training_edit_rms(cache):
    energy, elements = 0., 0
    for index in range(len(cache)):
        row = cache[index]
        difference = row["positive"].double() - row["neutral"].double()
        energy += difference.square().sum().item()
        elements += difference.numel()
    rms = math.sqrt(energy/elements) if elements else 0.
    if not math.isfinite(rms) or rms < 1e-4:
        raise ValueError("Training cache has no measurable native edit")
    return rms


class SharedCaptionEdit(nn.Module):
    def __init__(self, width, *, scalar_gain=False):
        super().__init__()
        n = BINS * width
        self.displacement = nn.Parameter(torch.zeros(BINS, width))
        self.register_buffer("query", torch.ones(1, n))
        self.gate = nn.Sequential(nn.Linear(n,16), nn.SiLU(), nn.Linear(16,1))
        self.mask = None if scalar_gain else nn.Sequential(nn.Linear(n,4,bias=False), nn.Linear(4,16))
        self.log_amplitude = nn.Parameter(torch.zeros(1))
        for head in (self.gate, self.mask):
            if head is not None:
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)

    def forward(self, caption, spatial_shape, branch, particles):
        if caption.ndim != 3 or caption.shape[-1] != self.displacement.shape[-1]:
            raise ValueError("Incompatible neutral caption for the shared displacement")
        # Resample valid positions into four relative token bins. The original
        # four-token toy is the identity case in both directions.
        pos = torch.arange(1,caption.shape[1]+1,device=caption.device)
        lengths = (caption.detach().abs().any(-1)*pos).amax(1).clamp_min(1).tolist()
        pooled = torch.stack([F.adaptive_avg_pool1d(row[:n].float().T,BINS).T for row,n in zip(caption,lengths)])
        features = pooled.flatten(1)
        gain = self.gate(features).exp().reshape(-1,1,1)
        if self.mask is None:
            mask = .5 * self.log_amplitude[0].exp()
        else:
            grid = self.log_amplitude.exp()*self.mask(features).sigmoid().reshape(-1,1,BINS,BINS)
            mask = F.interpolate(grid, size=spatial_shape, mode="bilinear", align_corners=False).unsqueeze(2)
        delta = self.displacement + branch(self.query,particles).reshape_as(self.displacement)
        edits = [F.pad(F.interpolate(delta.T[None],size=n,mode="linear",align_corners=False)[0],
                       (0,caption.shape[1]-n)).T for n in lengths]
        return gain*torch.stack(edits), mask

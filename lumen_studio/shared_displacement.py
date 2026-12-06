"""Small shared-caption generator for the four-token Anima effect-transfer toy."""
import hashlib

import torch
from torch import nn


FEATURE_RESIDUALS = ("neutral-field-smooth-even", "neutral-field-matched-odd")
CYCLE28_READOUTS = {"cycle28-neutral-even": FEATURE_RESIDUALS[0], "cycle28-neutral-odd": FEATURE_RESIDUALS[1]}
FIELD_RESIDUALS = ("neutral-field-affine", "neutral-field-affine-pooled", *FEATURE_RESIDUALS)


class NeutralFieldResidual(nn.Module):
    """Mix neutral output channels and optional site-local features with zero-initialized weights."""

    def __init__(self, channels, mode):
        super().__init__()
        if channels < 1 or mode not in FIELD_RESIDUALS:
            raise ValueError("Unknown neutral-field geometry")
        self.pooled = mode == "neutral-field-affine-pooled"
        self.weight = nn.Parameter(torch.zeros(channels, channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.feature_weight = nn.Parameter(torch.zeros(channels, channels)) if mode in FEATURE_RESIDUALS else None
        self.odd_feature = mode == "neutral-field-matched-odd"

    def forward(self, base):
        if base.ndim < 3 or base.shape[1] != self.bias.numel():
            raise ValueError("Neutral field must have the configured number of output channels")
        source = base.float()
        if self.pooled:
            source = source.mean(dim=tuple(range(2, source.ndim)), keepdim=True)
        edited = nn.functional.linear(source.movedim(1, -1), self.weight, self.bias)
        if self.feature_weight is not None:
            feature = source * (source / torch.hypot(source, torch.ones_like(source)))
            if self.odd_feature:
                feature = feature * source.sign()
            edited = edited + nn.functional.linear(feature.movedim(1, -1), self.feature_weight)
        return edited.movedim(-1, 1)


class SharedCaptionDisplacement(nn.Module):
    def __init__(self, *, donor=False, scalar_gain=False):
        super().__init__()
        self.donor = donor
        self.displacement = nn.Parameter(torch.zeros(4,16))
        self.register_buffer("query", torch.ones(1,64))
        self.register_buffer("donors", torch.empty(0,4,16) if not donor else torch.zeros(64,4,16))
        self.gate = nn.Sequential(nn.Linear(64,16),nn.SiLU(),nn.Linear(16,1))
        self.mask = None if scalar_gain else nn.Sequential(nn.Linear(64,4,bias=False),nn.Linear(4,16))
        self.log_amplitude = nn.Parameter(torch.zeros(1))
        for head in (self.gate,self.mask):
            if head is None:
                continue
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def conditioner(self, caption):
        if caption.ndim!=3 or caption.shape[1:]!=(4,16):
            raise ValueError("Expected four neutral toy caption tokens of width sixteen")
        if not self.donor:
            return caption.float()
        bank = self.donors
        if not bool(torch.isfinite(bank).all()) or not bool(bank.abs().any()):
            raise ValueError("The unrelated-caption control requires a populated neutral donor bank")
        # A deterministic unrelated caption is available even for singleton
        # native forwards. Hashes see the neutral input only and never the dose.
        rows = caption.detach().float().cpu().contiguous().numpy()
        indices = [int.from_bytes(hashlib.blake2b(row.tobytes(),digest_size=8).digest(),"big") % len(bank)
                   for row in rows]
        return bank[indices]

    def mask_for(self,caption):
        return self._field_gain(self.conditioner(caption).flatten(1))

    def _field_gain(self, text):
        if self.mask is None:
            return .5 * self.log_amplitude[0].exp()
        return self.log_amplitude.exp() * self.mask(text).sigmoid().reshape(-1,1,1,4,4)

    def forward(self,caption,branch,particles):
        text=self.conditioner(caption).flatten(1)
        gate=self.gate(text).exp().reshape(-1,1,1)
        delta=self.displacement+branch(self.query,particles).reshape(4,16)
        return gate*delta,self._field_gain(text)

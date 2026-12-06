"""Small shared-caption generator for the four-token Anima effect-transfer toy."""
import hashlib

import torch
from torch import nn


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


TOKEN_WEIGHTS = {"caption-token-weights": "own", "caption-token-weights-donor": "unrelated"}


class TokenWeightedDisplacement(SharedCaptionDisplacement):
    """Let neutral token content modulate the learned caption displacement."""
    def __init__(self, mode):
        if mode not in TOKEN_WEIGHTS.values():
            raise ValueError("Unknown token-weight conditioner")
        super().__init__(donor=mode=="unrelated",scalar_gain=True)
        self.key = nn.Parameter(torch.zeros(16))

    def token_weights(self,caption):
        context = self.conditioner(caption)
        logits = context @ self.key
        return logits.softmax(dim=1).unsqueeze(-1) * context.shape[1]

    def forward(self,caption,branch,particles):
        text = caption.float().flatten(1)
        gate = self.gate(text).exp().reshape(-1,1,1)
        displacement = self.displacement + branch(self.query,particles).reshape_as(self.displacement)
        return gate*self.token_weights(caption)*displacement,self._field_gain(text)

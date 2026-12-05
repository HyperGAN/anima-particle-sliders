"""Small shared-caption generator for the four-token Anima effect-transfer toy."""
import hashlib

import torch
from torch import nn


class SharedCaptionDisplacement(nn.Module):
    def __init__(self, *, donor=False):
        super().__init__()
        self.donor = donor
        self.displacement = nn.Parameter(torch.zeros(4,16))
        self.register_buffer("query", torch.ones(1,64))
        self.register_buffer("donors", torch.empty(0,4,16) if not donor else torch.zeros(64,4,16))
        self.gate = nn.Sequential(nn.Linear(64,16),nn.SiLU(),nn.Linear(16,1))
        self.mask = nn.Sequential(nn.Linear(64,4,bias=False),nn.Linear(4,16))
        self.log_amplitude = nn.Parameter(torch.zeros(1))
        for head in (self.gate,self.mask):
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
        text=self.conditioner(caption).flatten(1)
        return self.log_amplitude.exp() * self.mask(text).sigmoid().reshape(-1,1,1,4,4)

    def forward(self,caption,branch,particles):
        text=self.conditioner(caption).flatten(1)
        gate=self.gate(text).exp().reshape(-1,1,1)
        delta=self.displacement+branch(self.query,particles).reshape(4,16)
        mask=self.log_amplitude.exp()*self.mask(text).sigmoid().reshape(-1,1,1,4,4)
        return gate*delta,mask

"""Three soft caption splits learn four spatial patterns on the four-token toy."""
import hashlib

import torch
from torch import nn
from torch.nn import functional as F


class CaptionLeafRouter(nn.Module):
    def __init__(self, *, shuffle_features=False):
        super().__init__()
        self.shuffle_features = shuffle_features
        self.editor = nn.Sequential(nn.Linear(64,64), nn.SiLU(), nn.Linear(64,64))
        nn.init.normal_(self.editor[-1].weight, std=.05)
        nn.init.zeros_(self.editor[-1].bias)
        self.feature_logits = nn.Parameter(torch.randn(3,128)*.05)
        self.threshold = nn.Parameter(torch.zeros(3))
        self.log_slope = nn.Parameter(torch.zeros(3))
        # Distinct initial patterns allow the split parameters to receive a
        # first-update gradient. Initial weights are independent of all scenes.
        self.leaf_logits = nn.Parameter(torch.randn(4,16)*.05)
        self.amplitude = nn.Parameter(torch.tensor(.54))
        self.register_buffer("temperature", torch.tensor(1.))

    def set_step(self, index, steps):
        self.temperature.fill_(1 + 7*index/max(steps-1,1))

    def routing_input(self, flat):
        if not self.shuffle_features:
            return flat
        permutations = []
        for row in flat.detach().cpu().contiguous().numpy():
            seed = int.from_bytes(hashlib.blake2b(row.tobytes(), digest_size=8).digest(),"big")
            permutations.append(torch.randperm(64,generator=torch.Generator().manual_seed(seed)))
        return flat.gather(1, torch.stack(permutations).to(flat.device))

    def routes(self, flat):
        features = self.routing_input(flat)
        signed = torch.cat((features,-features),dim=1)
        selectors = (self.temperature*self.feature_logits).softmax(-1)
        gates = ((signed @ selectors.T-self.threshold)*self.log_slope.exp()).sigmoid()
        root, left, right = gates.unbind(1)
        return torch.stack(((1-root)*(1-left),(1-root)*left,root*(1-right),root*right),dim=1)

    def forward(self, caption, branch, particles):
        if caption.shape[1:] != (4,16):
            raise ValueError("Caption leaf routing requires four neutral tokens of width 16")
        flat = caption.float().flatten(1)
        edit = self.editor(flat) + branch(flat,particles)
        mask = F.softplus(self.amplitude)*(self.routes(flat) @ self.leaf_logits).sigmoid()
        return edit.reshape_as(caption), mask.reshape(-1,1,1,4,4)

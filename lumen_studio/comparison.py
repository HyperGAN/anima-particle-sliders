"""Architectures executed by the Anima-form toy in its 0.16.2 campaign."""
from dataclasses import dataclass
from math import prod

import torch
from torch import nn
from particle_sliders.reference import RoutedMLP, _SetBlock


@dataclass(frozen=True)
class Architecture:
    rank: int
    particles: int
    branch_width: int
    critic_tokens: int
    critic_width: int
    per_position: bool


BASE = "gmix-base"
V2 = "anima-v2"
ARCHITECTURES = {
    BASE: Architecture(8, 128, 48, 8, 48, False),
    # cycle28 recorded d_tokens=16 but PerPositionCritic constructed 4 x 32.
    V2: Architecture(16, 256, 96, 4, 32, True),
}


class WinnerBranch(nn.Module):
    def __init__(self, inputs, outputs, *, stabilized=False, alpha=8, normalize_router=False):
        super().__init__()
        arch = ARCHITECTURES[V2]
        self.down = nn.Linear(inputs, arch.rank, bias=False)
        self.routed = RoutedMLP(arch.rank, arch.rank, z_dim=4, width=arch.branch_width, router_width=16)
        self.alpha = 16 if stabilized else alpha
        if stabilized or normalize_router:
            self.routed.router = nn.Sequential(nn.LayerNorm(arch.rank, elementwise_affine=False), self.routed.router)
        self.up = nn.Linear(arch.rank, outputs, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** .5)
        nn.init.zeros_(self.up.weight)

    def forward(self, x, particles):
        return self.up(self.routed(self.down(x.float()), particles)) * (self.alpha / self.down.out_features)


class ComparisonCritic(nn.Module):
    """One shared gmix block. Native spatial sites take the place of toy sequence positions."""
    score_bound = 0

    def __init__(self, architecture, response_shape):
        super().__init__()
        self.arch = arch = ARCHITECTURES[architecture]
        _, channels, _, _, _ = response_shape
        inputs = channels if arch.per_position else prod(response_shape[1:])
        self.mix = nn.Linear(inputs, arch.critic_tokens * arch.critic_width)
        shape = (1, arch.critic_tokens, arch.critic_width)
        self.pos = nn.Parameter(torch.empty((1, *shape) if arch.per_position else shape))
        nn.init.normal_(self.pos, std=.02)
        self.block = _SetBlock(arch.critic_width, 4)
        self.norm = nn.RMSNorm(arch.critic_width, eps=1e-3)
        self.head = nn.Linear(2 * arch.critic_width, 1)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        if not arch.per_position:
            nn.init.normal_(self.mix.bias, std=.02)

    def forward(self, response, condition):
        # Both toy critics ignore the condition and return one raw logit per example.
        sites = response.movedim(1, -1).reshape(response.shape[0], -1, response.shape[1])
        features = sites.flatten(0, 1) if self.arch.per_position else sites.flatten(1)
        tokens = self.mix(features).reshape(-1, self.arch.critic_tokens, self.arch.critic_width)
        tokens = self.block(tokens + self.pos.view(1, self.arch.critic_tokens, self.arch.critic_width), key_padding_mask=None)
        pooled = torch.cat((self.norm(tokens.mean(1)), self.norm(tokens.amax(1))), dim=-1)
        return self.head(pooled).reshape(response.shape[0], -1).mean(1)


class PairedFormCritic(nn.Module):
    """Shared per-site encoder for the two pairs under the engine's common noise."""
    score_bound = 0
    width = 128

    def __init__(self, channels, response_scale, *, spectral_norm, width=128, coordinates="absolute", spatial=False, shuffle_neutral=False):
        if coordinates not in ("absolute", "edit") or not 1 <= width <= 512:
            raise ValueError("Invalid paired encoder configuration")
        super().__init__()
        self.width, self.coordinates = width, coordinates
        self.spatial, self.shuffle_neutral = spatial, shuffle_neutral
        self.response_scale = response_scale
        def linear(inputs, outputs):
            layer = nn.Linear(inputs, outputs)
            return nn.utils.spectral_norm(layer) if spectral_norm else layer
        self.enc = nn.Sequential(linear(2 * channels, self.width), nn.GELU(),
                                 linear(self.width * (2 if spatial else 1), self.width), nn.GELU(), linear(self.width, 1))

    def psi(self, candidate, neutral):
        if self.coordinates == "edit":
            candidate = candidate - neutral
        pair = torch.cat((candidate, neutral), dim=1).movedim(1, -1)
        if self.spatial:
            hidden = self.enc[1](self.enc[0](pair))
            tiles = torch.nn.functional.avg_pool2d(hidden.movedim(-1, 1), 2, stride=2, ceil_mode=True)
            pooled = tiles.repeat_interleave(2, -2).repeat_interleave(2, -1)
            pooled = pooled[:, :, :hidden.shape[1], :hidden.shape[2]].movedim(1, -1)
            # A nonlinear readout lets neighborhood and site features interact before averaging.
            merged = torch.cat((hidden, pooled), dim=-1)
            return self.enc[4](self.enc[3](self.enc[2](merged))).flatten(1).mean(1)
        return self.enc(pair).flatten(1).mean(1)

    def forward(self, response, condition):
        reference, neutral = (part.reshape_as(response) for part in condition.chunk(2, dim=1))
        if self.shuffle_neutral:
            neutral = neutral.roll(1, dims=0)
        candidate = reference + self.response_scale * response
        return self.psi(candidate, neutral) - self.psi(reference, neutral)

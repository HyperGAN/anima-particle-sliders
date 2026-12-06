"""Freely signed quadratic discriminants for native paired velocity fields."""
import math

import torch
from torch import nn


class EditCoordinateCritic(nn.Module):
    score_bound = 0

    def __init__(self, channels, response_scale, *, mode, edit_rms, sigma):
        super().__init__()
        if mode != 'edit-quadratic' or not all(math.isfinite(v) and v>0 for v in (response_scale, sigma, edit_rms)):
            raise ValueError('Invalid native edit-coordinate configuration')
        self.mode = mode
        self.response_scale = response_scale
        self.register_buffer('training_edit_rms', torch.tensor(float(edit_rms)))
        self.register_buffer('feature_scale', torch.tensor(math.hypot(edit_rms, sigma*response_scale)))
        def matrix():
            linear = nn.Linear(channels, channels, bias=False)
            nn.init.normal_(linear.weight, std=.01/math.sqrt(channels))
            return nn.utils.spectral_norm(linear)
        self.self_term = matrix()
        self.cross_term = matrix()
        # SN fixes a matrix norm independently of the weight-init scale. Two
        # freely signed scalar gains separately set the initial effective scale.
        self.gains = nn.Parameter(torch.full((2,), .01))
        self.linear = nn.Parameter(torch.randn(channels)*(.01/math.sqrt(channels)))

    def forward(self, response, condition):
        ref, neutral = (v.reshape_as(response) for v in condition.chunk(2, 1))
        candidate = ref + self.response_scale*response
        # The engine places the same noise on real and fake *samples*. The
        # conditioning fields (reference and neutral) stay clean on both sides.
        candidate = candidate-neutral
        ref = ref-neutral
        u = candidate.flatten(2).transpose(1,2)/self.feature_scale
        v = ref.flatten(2).transpose(1,2)/self.feature_scale
        # u^T A u uses only the symmetric part of A without a second SN call.
        quadratic = self.gains[0]*self.self_term(u) + self.gains[1]*self.cross_term(v)
        return ((u*quadratic).mean(-1) + (u@self.linear)/math.sqrt(u.shape[-1])).mean(1)

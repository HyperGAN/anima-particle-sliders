"""Freely signed quadratic discriminants for native paired velocity fields."""
import math

import torch
from torch import nn

INITIAL_NORM_ONLY = "caption-scalar-initial-critic-norm"

MODES = ('edit-quadratic', 'absolute-quadratic', 'permuted-quadratic')


class EditCoordinateCritic(nn.Module):
    score_bound = 0

    def __init__(self, channels, response_scale, *, mode, edit_rms, sigma):
        super().__init__()
        if mode not in MODES or not all(math.isfinite(v) and v>0 for v in (response_scale, sigma, edit_rms)):
            raise ValueError('Invalid native edit-coordinate configuration')
        self.mode = mode
        self.response_scale = response_scale
        self.register_buffer('training_edit_rms', torch.tensor(float(edit_rms)))
        self.register_buffer('feature_scale', torch.tensor(math.hypot(edit_rms, sigma*response_scale)))
        order = torch.randperm(16, generator=torch.Generator().manual_seed(617))
        shift = torch.empty_like(order)
        shift[order] = order.roll(1)
        self.register_buffer('site_order', shift)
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

    @torch.no_grad()
    def materialize_initial_matrices(self):
        """Keep the exact first effective matrices as unconstrained parameters before optimizer creation."""
        for layer in (self.self_term, self.cross_term):
            # The first stock forward takes one power iteration, on the same device.
            layer(layer.weight_orig.new_zeros((1, layer.in_features)))
            nn.utils.remove_spectral_norm(layer)

    def forward(self, response, condition):
        ref, neutral = (v.reshape_as(response) for v in condition.chunk(2, 1))
        candidate = ref + self.response_scale*response
        # The engine places the same noise on real and fake *samples*. The
        # conditioning fields (reference and neutral) stay clean on both sides.
        if self.mode != 'absolute-quadratic':
            candidate = candidate-neutral
            ref = ref-neutral
        u = candidate.flatten(2).transpose(1,2)/self.feature_scale
        v = ref.flatten(2).transpose(1,2)/self.feature_scale
        if self.mode == 'permuted-quadratic':
            if v.shape[1] != len(self.site_order):
                raise ValueError('Shuffled toy control expects sixteen spatial sites')
            v = v[:,self.site_order]
        # u^T A u uses only the symmetric part of A without a second SN call.
        quadratic = self.gains[0]*self.self_term(u) + self.gains[1]*self.cross_term(v)
        return ((u*quadratic).mean(-1) + (u@self.linear)/math.sqrt(u.shape[-1])).mean(1)

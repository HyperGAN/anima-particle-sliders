"""Freely signed quadratic discriminants for native paired velocity fields."""
import math

import torch
from torch import nn

MODES = ('edit-quadratic', 'absolute-quadratic', 'permuted-quadratic')


PAIR_SCALARS = {
    "scalar-center-edit": ("reference-edit", True),
    "scalar-neutral-score": ("neutral", False),
    "scalar-pair-score": ("neutral", True),
}

WEIGHTED_SCALARS = {
    "scalar-edit-energy": "aligned",
    "scalar-misplaced-energy": "shifted",
}


def reference_weights(reference, alignment):
    """Allocate half the critic reduction to the observed edit energy, within each example."""
    energy = reference.detach().float().square().mean(dim=-1)
    total = energy.sum(dim=1, keepdim=True)
    n = energy.shape[1]
    relative = energy * n / torch.where(total > 0, total, torch.ones_like(total))
    weights = torch.where(total > 0, 0.5 + 0.5 * relative, torch.ones_like(energy))
    if alignment == "shifted":
        return weights.roll(n // 2, dims=1)
    if alignment != "aligned":
        raise ValueError("Unknown reference-weight alignment")
    return weights


class EditCoordinateCritic(nn.Module):
    score_bound = 0

    def __init__(self, channels, response_scale, *, mode, edit_rms, sigma, weighting=None, pair_variant=None, neutral_rms=None):
        super().__init__()
        if mode not in MODES or not all(math.isfinite(v) and v>0 for v in (response_scale, sigma, edit_rms)):
            raise ValueError('Invalid native edit-coordinate configuration')
        if weighting is not None and (mode != "edit-quadratic" or weighting not in WEIGHTED_SCALARS.values()):
            raise ValueError("Edit weighting requires the signed edit-coordinate critic")
        if pair_variant is not None and (pair_variant not in PAIR_SCALARS or mode != "edit-quadratic" or weighting is not None):
            raise ValueError("The paired quadratic requires the uniform edit-coordinate critic")
        self.pair_variant = pair_variant
        if pair_variant and PAIR_SCALARS[pair_variant][0] == "neutral":
            if neutral_rms is None or not math.isfinite(neutral_rms) or neutral_rms <= 0:
                raise ValueError("The neutral context requires positive training-field RMS")
            self.register_buffer("neutral_context_ratio", torch.tensor(edit_rms/neutral_rms))
        self.weighting = weighting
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
        if self.pair_variant is not None:
            context_name, subtract = PAIR_SCALARS[self.pair_variant]
            context = (neutral.flatten(2).transpose(1,2)*self.neutral_context_ratio/self.feature_scale
                       if context_name == "neutral" else v)
            # Use each SN matrix once so both pair-encoder passes share its effective weight.
            positions = torch.cat((u,v),dim=1) if subtract else u
            cross = self.cross_term(context)
            context_term = torch.cat((cross,cross),dim=1) if subtract else cross
            quadratic = self.gains[0]*self.self_term(positions) + self.gains[1]*context_term
            sites = (positions*quadratic).mean(-1) + (positions@self.linear)/math.sqrt(u.shape[-1])
            if subtract:
                candidate_score, reference_score = sites.chunk(2,dim=1)
                sites = candidate_score-reference_score
            return sites.mean(1)
        # u^T A u uses only the symmetric part of A without a second SN call.
        quadratic = self.gains[0]*self.self_term(u) + self.gains[1]*self.cross_term(v)
        sites = (u*quadratic).mean(-1) + (u@self.linear)/math.sqrt(u.shape[-1])
        if self.weighting is not None:
            sites = sites * reference_weights(v, self.weighting)
        return sites.mean(1)

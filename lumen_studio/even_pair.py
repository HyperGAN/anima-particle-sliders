"""Local comparison with learnable odd and even responses to paired feature changes."""
import torch
from torch import nn

MODES = ('pair-quadratic', 'pair-odd', 'pair-quadratic-shuffled')


class FeatureParityCritic(nn.Module):
    score_bound = 0

    def __init__(self, channels, response_scale, *, width, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError('Unknown paired feature comparison')
        self.mode = mode
        self.response_scale = response_scale
        sn = nn.utils.spectral_norm
        self.encoder = nn.Sequential(sn(nn.Linear(2*channels, width)), nn.GELU(), sn(nn.Linear(width, width)), nn.GELU())
        self.head = nn.Sequential(sn(nn.Linear(2*width, width)), nn.GELU(), sn(nn.Linear(width, 1)))
        seq = torch.randperm(16, generator=torch.Generator().manual_seed(617))
        order = torch.empty_like(seq)
        order[seq] = seq.roll(1)
        self.register_buffer('site_order', order)

    def forward(self, response, condition):
        reference, neutral = (v.reshape_as(response) for v in condition.chunk(2, 1))
        candidate = reference + self.response_scale * response
        pairs = torch.cat((torch.cat((candidate, neutral), 1), torch.cat((reference, neutral), 1)), 0)
        site_rows = pairs.movedim(1, -1).reshape(len(pairs), -1, pairs.size(1))
        hc, hr = self.encoder(site_rows).chunk(2)
        context = hr
        if self.mode == 'pair-quadratic-shuffled':
            if hr.size(1) != len(self.site_order):
                raise ValueError('The site-shuffled toy comparison expects sixteen sites')
            context = hr[:, self.site_order]
        difference = hc - context
        if self.mode == 'pair-odd':
            comparison = -difference
        else:
            comparison = hr - context
        def features(d):
            return torch.cat((d, d.square()), -1)
        u, v = self.head(torch.cat((features(difference), features(comparison)))).chunk(2)
        # The odd response has the same local linear slope and parameter count
        # as the general response, while its even component cancels exactly.
        scale = .5 if self.mode == 'pair-odd' else 1.
        return scale * (u-v).mean((1, 2))

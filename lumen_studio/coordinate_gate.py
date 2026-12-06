"""Neutral-caption coordinate selection for a factorized spatial slider mask."""
import hashlib

import torch
from torch import nn

MODES=('factor-sparse','factor-dense','factor-linear','factor-donor')
SPLIT, REVERSE, SPLIT_DONOR = "factor-split", "factor-reverse", "factor-split-donor"
LINEAR_DONOR = "factor-linear-donor"
SIMPLEX_MIX = "simplex-mix"
UNIFORM_MIX = "simplex-uniform"
SEPARATE_MIX = "decoupled-simplex-mix"
SHARED_MIX = "shared-simplex-split"
SEPARATE_DONOR = "decoupled-simplex-donor"
QUADRATIC_GAIN_MIX = (SEPARATE_MIX, SHARED_MIX, SEPARATE_DONOR)
LEARNED_MIX_MODES = (SIMPLEX_MIX, *QUADRATIC_GAIN_MIX)
MIX_MODES = (*LEARNED_MIX_MODES, UNIFORM_MIX)
ALL_MODES = (*MODES, SPLIT, REVERSE, SPLIT_DONOR, LINEAR_DONOR, *MIX_MODES)
FORMATS={name:f'anima-toy-neutral-{name}-v1' for name in ALL_MODES}


def simplex_projection(logits):
    """Euclidean projection onto the probability simplex, differentiated on its support."""
    ordered=logits.sort(descending=True).values
    idx=torch.arange(1,len(logits)+1,device=logits.device,dtype=logits.dtype)
    threshold=(ordered.cumsum(0)-1)/idx
    active=(ordered>threshold).sum().clamp_min(1)
    return (logits-threshold[active-1]).clamp_min(0)


class CoordinateGate(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in ALL_MODES:raise ValueError('Unknown coordinate gate')
        self.mode=mode
        self.donor=mode in ('factor-donor', SPLIT_DONOR, LINEAR_DONOR, SEPARATE_DONOR)
        self.register_buffer('query',torch.ones(1,64))
        self.register_buffer('donors',torch.zeros(64,4,16) if self.donor else torch.empty(0,4,16))
        self.displacement=nn.Parameter(torch.randn(4,16)*.05)
        self.importance=nn.Parameter(torch.zeros(64))
        if mode in (SEPARATE_MIX, SEPARATE_DONOR):
            self.gain_importance = nn.Parameter(torch.zeros(64))
        self.gate=nn.Linear(128,1)
        self.mask=nn.Linear(128,8)
        for layer in (self.gate,self.mask):
            nn.init.normal_(layer.weight,std=.005)
            nn.init.zeros_(layer.bias)
        if mode == UNIFORM_MIX:
            # The stock engine requires every registered generator parameter to affect the response.
            # Constructing the common head above preserves the matched initialization sequence.
            del self.mask
        elif mode in LEARNED_MIX_MODES:
            # Start with identical, flat masks and keep the base generator's RNG sequence.
            nn.init.zeros_(self.mask.weight)
            self.mixture_weight = nn.Parameter(torch.zeros(64))
            self.mixture_bias = nn.Parameter(torch.zeros(()))
            self.temperature_logit = nn.Parameter(torch.tensor(-2.))
        else:
            self.log_amplitude=nn.Parameter(torch.zeros(()))

    def spatial_allocation(self, logits, neutral):
        if self.mode == UNIFORM_MIX:
            return torch.ones_like(logits)
        flat = logits.flatten(1)
        temperature = 1 + nn.functional.softplus(self.temperature_logit)
        shares = (temperature * flat).softmax(dim=1).reshape_as(logits)
        mix = torch.sigmoid(neutral @ self.mixture_weight + self.mixture_bias)
        return 1 + mix[:, None, None] * (flat.shape[1] * shares - 1)

    def conditioner(self,caption):
        if caption.shape[1:]!=(4,16):raise ValueError('Expected four neutral caption tokens of width sixteen')
        if not self.donor:return caption.float()
        if not self.donors.abs().any():raise ValueError('The unrelated neutral-caption bank is empty')
        ids=[int.from_bytes(hashlib.blake2b(row.tobytes(),digest_size=8).digest(),'big')%len(self.donors)
             for row in caption.detach().float().cpu().contiguous().numpy()]
        return self.donors[ids]

    def weights(self):
        # At zero logits both laws return all ones with matching first derivatives.
        n=len(self.importance)
        if self.mode=='factor-dense':return n*(n*self.importance).softmax(0)
        return n*simplex_projection(self.importance)

    def forward(self,caption,branch,particles):
        x=self.conditioner(caption).flatten(1);weight=self.weights()
        signed=x*weight
        linear=torch.cat((signed,torch.zeros_like(signed)),1)
        quadratic=torch.cat((signed,(x.square()-1)*weight),1)
        mask_features=linear if self.mode in ("factor-linear",SPLIT,SPLIT_DONOR,LINEAR_DONOR,*MIX_MODES) else quadratic
        gain_features=linear if self.mode in ("factor-linear",REVERSE,LINEAR_DONOR,SIMPLEX_MIX,UNIFORM_MIX) else quadratic
        if self.mode in (SEPARATE_MIX, SEPARATE_DONOR):
            gain_weight = self.gain_importance.numel() * simplex_projection(self.gain_importance)
            gain_features = torch.cat((x * gain_weight, (x.square() - 1) * gain_weight), dim=1)
        if self.mode == UNIFORM_MIX:
            mask = x.new_ones((len(x), 4, 4))
        else:
            row, column = self.mask(mask_features).chunk(2, dim=1)
            logits = row.unsqueeze(2) + column.unsqueeze(1)
            if self.mode in LEARNED_MIX_MODES:
                mask = self.spatial_allocation(logits, x)
            else:
                mask = self.log_amplitude.exp() * logits.sigmoid()
        gate=(2*(self.gate(gain_features)/2).tanh()).exp().reshape(-1,1,1)
        edit=self.displacement+branch(self.query,particles).reshape(4,16)
        return gate*edit,mask.reshape(-1,1,1,4,4)

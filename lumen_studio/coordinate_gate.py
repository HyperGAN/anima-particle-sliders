"""Neutral-caption coordinate selection for a factorized spatial slider mask."""
import hashlib

import torch
from torch import nn

MODES=('factor-sparse','factor-dense','factor-linear','factor-donor')
SPLIT, REVERSE, SPLIT_DONOR = "factor-split", "factor-reverse", "factor-split-donor"
LINEAR_DONOR = "factor-linear-donor"
CONJUNCTION = "conjunction"
CONJUNCTION_PERMUTED = "conjunction-permuted"
CONJUNCTION_MODES = (CONJUNCTION, CONJUNCTION_PERMUTED)
ALL_MODES = (*MODES, SPLIT, REVERSE, SPLIT_DONOR, LINEAR_DONOR, *CONJUNCTION_MODES)
FORMATS={name:f'anima-toy-neutral-{name}-v1' for name in ALL_MODES}


def simplex_projection(logits):
    """Euclidean projection onto the probability simplex, differentiated on its support."""
    ordered=logits.sort(descending=True).values
    idx=torch.arange(1,len(logits)+1,device=logits.device,dtype=logits.dtype)
    threshold=(ordered.cumsum(0)-1)/idx
    active=(ordered>threshold).sum().clamp_min(1)
    return (logits-threshold[active-1]).clamp_min(0)


def spatial_mask(row, column, conjunction):
    row = row.unsqueeze(2)
    column = column.unsqueeze(1)
    if conjunction:
        return 2 * row.sigmoid() * column.sigmoid()
    return (row + column).sigmoid()


class CoordinateGate(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in ALL_MODES:raise ValueError('Unknown coordinate gate')
        self.mode=mode
        self.donor=mode in ('factor-donor', SPLIT_DONOR, LINEAR_DONOR)
        if mode == CONJUNCTION_PERMUTED:
            self.register_buffer('site_order',torch.arange(16))
        self.register_buffer('query',torch.ones(1,64))
        self.register_buffer('donors',torch.zeros(64,4,16) if self.donor else torch.empty(0,4,16))
        self.displacement=nn.Parameter(torch.randn(4,16)*.05)
        self.importance=nn.Parameter(torch.zeros(64))
        self.gate=nn.Linear(128,1)
        self.mask=nn.Linear(128,8)
        for layer in (self.gate,self.mask):
            nn.init.normal_(layer.weight,std=.005)
            nn.init.zeros_(layer.bias)
        self.log_amplitude=nn.Parameter(torch.zeros(()))

    def configure_site_order(self, seed):
        rng = torch.Generator().manual_seed(seed + 117611)
        natural = torch.arange(len(self.site_order))
        order = torch.randperm(len(natural), generator=rng)
        while torch.any(order == natural):
            order = torch.randperm(len(natural), generator=rng)
        self.site_order.copy_(order)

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
        mask_features=linear if self.mode in ("factor-linear",SPLIT,SPLIT_DONOR,LINEAR_DONOR,*CONJUNCTION_MODES) else quadratic
        gain_features=linear if self.mode in ("factor-linear",REVERSE,LINEAR_DONOR,*CONJUNCTION_MODES) else quadratic
        row,column=self.mask(mask_features).chunk(2,dim=1)
        mask=self.log_amplitude.exp()*spatial_mask(row,column,self.mode in CONJUNCTION_MODES)
        if self.mode == CONJUNCTION_PERMUTED:
            mask = mask.flatten(1)[:, self.site_order].reshape_as(mask)
        gate=(2*(self.gate(gain_features)/2).tanh()).exp().reshape(-1,1,1)
        edit=self.displacement+branch(self.query,particles).reshape(4,16)
        return gate*edit,mask.reshape(-1,1,1,4,4)

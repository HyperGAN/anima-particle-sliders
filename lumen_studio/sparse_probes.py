"""Learned coordinate projections for scene-level magnitude and spatial pattern on the toy."""
import hashlib

import torch
from torch import nn
from torch.nn import functional as F


class CaptionProbes(nn.Module):
    donor=False

    def __init__(self,mode):
        super().__init__()
        if mode not in ('sparse','dense','shuffle'):
            raise ValueError('Unknown toy projection')
        self.mode=mode
        self.displacement=nn.Parameter(torch.randn(4,16)*.1)
        self.register_buffer('query',torch.ones(1,64))
        self.register_buffer('temperature',torch.tensor(1.))
        initial=torch.randn(4,64)
        self.probes=nn.Parameter(initial.softmax(dim=1) if mode=='dense' else initial)
        self.gate=nn.Sequential(nn.Linear(8,8),nn.SiLU(),nn.Linear(8,1))
        self.mask=nn.Sequential(nn.Linear(8,16),nn.SiLU(),nn.Linear(16,16))
        self.amplitude=nn.Parameter(torch.tensor(.54))
        # Small distinct heads let all probes receive gradients from the start.
        for head in (self.gate,self.mask):
            nn.init.normal_(head[-1].weight,std=.05)
            nn.init.zeros_(head[-1].bias)

    def set_step(self,index,steps):
        self.temperature.fill_(1+7*index/max(1,steps-1))

    def weights(self):
        if self.mode=='dense':return self.probes
        return (self.probes*self.temperature).softmax(dim=1)

    def features(self,caption):
        if caption.shape[1:]!=(4,16):raise ValueError('Expected four tokens with sixteen channels')
        flat=caption.float().flatten(1)
        if self.mode=='shuffle':
            perms=[]
            for row in flat.detach().cpu().contiguous().numpy():
                seed=int.from_bytes(hashlib.blake2b(row.tobytes(),digest_size=8).digest(),'big')
                perms.append(torch.randperm(64,generator=torch.Generator().manual_seed(seed)))
            flat=flat.gather(1,torch.stack(perms).to(flat.device))
        z=flat@self.weights().T
        return torch.cat((z,z.abs()),dim=1)

    def forward(self,caption,branch,particles):
        z=self.features(caption)
        edit=self.displacement+branch(self.query,particles).reshape(4,16)
        mask=F.softplus(self.amplitude)*self.mask(z).sigmoid().reshape(-1,1,1,4,4)
        return self.gate(z).exp().reshape(-1,1,1)*edit,mask

"""A trainable local relation on two representations of a candidate and its neutral."""
import torch
from torch import nn


class LearnedPairRelation(nn.Module):
    score_bound=0

    def __init__(self,channels,response_scale,*,width=128,shuffled=False):
        super().__init__()
        self.response_scale=response_scale
        self.shuffled=shuffled
        def linear(inputs,outputs):
            return nn.utils.spectral_norm(nn.Linear(inputs,outputs))
        self.encoder=nn.Sequential(linear(2*channels,width),nn.GELU(),linear(width,width),nn.GELU())
        self.relation=nn.Sequential(linear(3*width,width),nn.GELU(),linear(width,1))
        order=torch.randperm(16,generator=torch.Generator().manual_seed(617))
        permutation=torch.empty_like(order)
        permutation[order]=order.roll(1)
        self.register_buffer('reference_order',permutation)

    def forward(self,response,condition):
        ref,neutral=(v.reshape_as(response) for v in condition.chunk(2,dim=1))
        candidate=ref+self.response_scale*response
        b=len(ref)
        pairs=torch.cat((torch.cat((candidate,neutral),1),torch.cat((ref,neutral),1)),0)
        pairs=pairs.movedim(1,-1).reshape(2*b,-1,pairs.shape[1])
        candidate_features,reference_features=self.encoder(pairs).chunk(2,dim=0)
        context=reference_features
        if self.shuffled:
            if context.shape[1]!=len(self.reference_order):
                raise ValueError('Site-shuffled relation requires sixteen toy field sites')
            context=context[:,self.reference_order]
        def inputs(h):
            delta=h-context
            return torch.cat((delta,delta.abs(),context),dim=-1)
        # Center both scores against the same context, including in the null.
        # One batched encoder and relation call shares the SN state across sides.
        logits=self.relation(torch.cat((inputs(candidate_features),inputs(reference_features)),dim=0))
        a,b=logits.chunk(2,dim=0)
        return (a-b).mean((1,2))

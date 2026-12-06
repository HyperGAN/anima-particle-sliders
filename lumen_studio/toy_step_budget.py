"""Matched toy training profiles for shared caption displacement."""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class Budget:
    batch: int
    network_lr: float
    donor: bool = False


PROFILES = {
    'budget-fast': Budget(16,.015),
    'budget-donor': Budget(16,.015,donor=True),
    'budget-slow': Budget(16,.00075),
    'budget-small': Budget(2,.015),
}


def initialize_displacement(parameter,seed):
    # Reproduce the same fresh, data-independent displacement on either card.
    # A private generator keeps all downstream critic and bank draws paired.
    rng=torch.Generator().manual_seed(seed+61541)
    initial=.05*torch.randn(parameter.shape,generator=rng)
    with torch.no_grad():
        parameter.copy_(initial.to(parameter))


def optimizer_rates(game):
    owners={id(p):role for role,net in (('network',game.network),('bank',game.prior),('critic',game.critic))
            if net is not None for p in net.parameters()}
    rates={}
    for optimizer in (game.opt_g,game.opt_d):
        for group in optimizer.param_groups:
            roles={owners[id(p)] for p in group['params']}
            if len(roles)!=1:raise ValueError('Mixed optimizer rate group')
            rates.setdefault(roles.pop(),[]).append(float(group['lr']))
    return rates

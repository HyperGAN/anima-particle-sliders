"""Read-only native velocity and optimizer observations around complete stock updates."""
import torch
from torch.nn import functional as F
from toy import VARIATION

TICKS = set(range(1,17)) | {64,128,256,448}


def rates(game):
    owners = {}
    for label,module in (('network',game.network),('critic',game.critic),('prior',game.prior)):
        if module is not None:
            for name,param in module.named_parameters():
                owners[id(param)]=(label,name)
    groups = []
    for opt in (game.opt_g,game.opt_d):
        for group in opt.param_groups:
            parameters=[owners[id(p)] for p in group['params']]
            labels={a for a,_ in parameters}
            if len(labels)!=1:
                raise ValueError('A mixed optimizer group cannot isolate the network learning rate')
            groups.append(dict(owner=labels.pop(),names=[n for _,n in parameters],lr=group['lr']))
    return groups


class FieldStepProbe:
    @torch.no_grad()
    def __init__(self,rt,calibration,scale):
        self.rt=rt
        ix=slice(0,16)
        self.x,self.text=calibration.x[ix],calibration.tokens[ix]
        with rt.mixer.scales({}):
            self.off=rt.predict(self.x,650.,self.text).double().flatten(1)
            self.target=calibration.predictor(rt,1.,scale,ix)(self.x,650.,None).double().flatten(1)
        self.records=[]

    @torch.no_grad()
    def field(self):
        with self.rt.mixer.scales({VARIATION:1.}):
            return self.rt.predict(self.x,650.,self.text).double().flatten(1)

    @torch.no_grad()
    def record(self,owner,tick,before):
        after=self.field()
        move=after-before
        remaining=self.target-before
        target=self.target-self.off
        active=(move.norm(dim=1)>0)
        def projected(vec,direction):
            return (vec*direction).sum(1)/direction.square().sum(1).clamp_min(1e-16)
        self.records.append(dict(tick=tick,step_cosine=F.cosine_similarity(move,remaining).mean().item(),
                            positive_scenes=int(((move*remaining).sum(1)>0).sum()),moving_scenes=int(active.sum()),
                            mean_projected_step=projected(move,remaining).mean().item(),step_rms=move.square().mean().sqrt().item(),
                            target_rms=target.square().mean().sqrt().item(),
                            cumulative_cosine=F.cosine_similarity(after-self.off,target).mean().item(),
                            cumulative_projected_gain=projected(after-self.off,target).median().item(),
                            rates=rates(owner.game)))

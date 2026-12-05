"""Evaluation-only privilege test through the actual dual-field adapter entry point."""
import argparse
import json
from pathlib import Path
from statistics import fmean

import torch
from torch import nn
from caption_order_probe import quadrant
from effect_trials import EFFECTS, Scenes, train_scale
from located_score import PROTOCOL, measure, references
from lumen_studio.particles import ParticleAdapter
from toy import VARIATION, atomic_json, runtime


class AnalyticWitness(nn.Module):
    """Teacher law for testing numeric reach only. Never used for fitting or selection."""
    def __init__(self,effect,scale):
        super().__init__()
        self.effect=effect
        self.scale=scale

    def forward(self,caption,branch,particles):
        text=caption.float()

        delta=torch.zeros_like(text)
        delta[:,0,:4]=text.new_tensor([2.,-1.5,1.,2.5])
        if self.effect=='context':
            delta*= (.35+1.3*torch.sigmoid(2*(text[:,1,:4].norm(dim=1)-1.9)))[:,None,None]
        unit=text.new_ones((len(text),1,1,4,4))
        mask=quadrant(text,unit) if self.effect=='quadrant' else unit
        return delta,self.scale*mask


@torch.no_grad()
def one(seed):
    effects={}
    for e in EFFECTS:
        rt=runtime(seed,'cpu')
        train=Scenes.make(seed+10000,64,rt.device,e)
        test=Scenes.make(seed+30000,128,rt.device,e)
        scale,*_=train_scale(rt,train,e)
        panel=test.panel(rt,scale);ref=references(rt,test,scale,panel)
        effects[e]={}
        for variant in ('dual-spatial','dual-precast','shared-disp-g'):
            adapter=ParticleAdapter(rt.transformer,winner=True,generator_variant=variant)
            adapter.field_blend=AnalyticWitness(e,scale)
            rt.mixer.add(VARIATION,adapter)
            # The scorer invokes runtime.predict at real half/full gain through the installed adapter.
            effects[e][variant]=measure(rt,panel,ref,test.mask,1.,{})['score']
            rt.mixer.close()
        if abs(effects[e]['shared-disp-g']-100)>1e-7 or abs(effects[e]['dual-precast']-100)>1e-7:
            raise ValueError('A true edit before the cast failed the native numeric sanity check')
    return dict(seed=seed,effects=effects,means={v:fmean(fields[v] for fields in effects.values()) for v in effects[e]})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    rows=[one(s) for s in (28123,28229,28349)]
    atomic_json(a.output,dict(protocol=PROTOCOL,scope='privileged, untrained numeric precision witness on native adapter entry; fixed dial 1',rows=rows))
    print(json.dumps([r['means'] for r in rows]),flush=True)

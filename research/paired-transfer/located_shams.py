"""Freeze positive and negative controls before ranking a learned candidate with score v2."""
import hashlib
import json
from pathlib import Path
import sys
from dataclasses import replace
from statistics import fmean

import torch
from effect_trials import EFFECTS, Scenes, train_scale
from located_score import PROTOCOL, pair_score, references
from toy import GAINS, atomic_json, runtime, trajectory

SEEDS=(17027,17137,17257)
GAINS_EXT=(*GAINS,6.,7.,8.,9.,10.)

def orthogonal_drift(off,target,base,mask,noise):
    t=(target-off).double()
    a=t*mask
    b=(base-off).double()*(1-mask)
    z=noise.double()
    for direction in (a,b):
        coef=(z*direction).sum(1,keepdim=True)/direction.square().sum(1,keepdim=True).clamp_min(1e-16)
        z=z-coef*direction
    ratio=(a.square().flatten(1).sum(1)/z.square().flatten(1).sum(1).clamp_min(1e-12)).sqrt()
    return target.double()+3*ratio[:,None,None,None,None]*z

@torch.no_grad()
def sham(seed):
    rt=runtime(seed,'cpu')
    output={}
    for effect in EFFECTS:
        train,cal,held=[Scenes.make(seed+offset,n,rt.device,effect) for offset,n in ((10000,64),(20000,64),(30000,128))]
        scale,*_=train_scale(rt,train,effect)
        def test(data,values,controls=False):
            panel=data.panel(rt,scale)
            ref=references(rt,data,scale,panel)
            off,half,full=panel[3:]
            def score(h,f):return pair_score(panel,ref,data.mask,h,f)['score']
            row={}
            if controls:
                noise=torch.randn(off.shape,generator=torch.Generator().manual_seed(seed+23))
                row=dict(exact=score(half,full),off=score(off,off),twice=score(off+2*(half-off),off+2*(full-off)),
                         missed_half=score(off,full),orthogonal=score(orthogonal_drift(off,half,ref[0],data.mask,noise),
                                                                orthogonal_drift(off,full,ref[1],data.mask,noise)))
                sign = torch.ones_like(data.mask)
                sign[..., ::2] = -1
                for name, directions in (("mixed_inside", (data.mask*(half-off),data.mask*(full-off))),
                                         ("mixed_outside", ((1-data.mask)*(ref[0]-off),(1-data.mask)*(ref[1]-off)))):
                    row[name]=score(half+sign*directions[0],full+sign*directions[1])
            cases={'diffuse':replace(data,mask=torch.ones_like(data.mask)),
                   'wrong':replace(data,mask=data.mask.roll(data.mask.shape[-1]//2,-1))}
            for name,gains in values.items():
                cache={}
                def predict(gain):
                    if gain not in cache:
                        cache[gain]=trajectory(rt,data.x,data.tokens,predict=cases[name].predictor(rt,gain,scale))[1]
                    return cache[gain]
                row[name]=[dict(gain=g,score=score(predict(g/2),predict(g))) for g in gains]
            return row
        curves=test(cal,{k:GAINS_EXT for k in ('diffuse','wrong')})
        selected={k:[max(v,key=lambda x:(x['score'],-x['gain']))['gain']] for k,v in curves.items()}
        val=test(held,selected,controls=True)
        assert abs(val['exact']-100)<1e-7 and abs(val['off'])<1e-7 and val['twice']<.002
        assert 90<=val['orthogonal']<=100 and abs(val['missed_half']-200/3)<1e-7
        assert val['mixed_inside'] < .002
        if effect == 'quadrant':
            assert val['mixed_outside'] < .002
        output[effect]=val
    rt.mixer.close()
    totals={k:fmean(output[e][k][0]['score'] for e in EFFECTS) for k in ('diffuse','wrong')}
    if max(totals.values())>=90:raise ValueError(f'Spatial sham passed: {totals}')
    return dict(seed=seed,effects=output,sham_means=totals)

if __name__=='__main__':
    out=Path(sys.argv[1])
    out.parent.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__).with_name(n) for n in ('located_score.py','located_shams.py','toy.py','effect_trials.py')]
    data=dict(protocol=PROTOCOL,source={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},seeds=SEEDS,
              solved_threshold=95.,rows=[sham(s) for s in SEEDS])
    atomic_json(out,data)
    print(json.dumps([d['sham_means'] for d in data['rows']]),flush=True)

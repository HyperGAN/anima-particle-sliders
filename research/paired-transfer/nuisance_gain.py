"""Diagnostic recovery of individual response magnitudes using only paired native training fields."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file

from effect_trials import EFFECTS,Scenes,train_scale
from edit_identification import evaluate,mask_for,tree_json
from field_information import choose
from gain_regression import nested_gate,predict_gate
from located_score import PROTOCOL
from toy import GAINS,atomic_json,runtime,training_cache

SEED=22003
STEPS=300
DIALS=(*GAINS,6.,7.,8.,9.,10.)


class FittedEdit:
    def __init__(self,delta,log_amp,gate):
        self.delta=delta.detach()
        self.log_amp=log_amp.detach()
        self.gate=gate

    def field(self,rt,x,t,caption,mask,dose,neutral=None):
        flat=caption.detach().flatten(1).cpu().double().numpy()
        predicted=predict_gate(self.gate,flat)
        g=torch.from_numpy(predicted).to(caption).exp().view(-1,1,1)
        off=rt.predict(x,t,caption) if neutral is None else neutral
        moved=rt.predict(x,t,caption.float()+dose*g*self.delta)
        return (off+self.log_amp.exp()*mask*(moved-off)).to(rt.dtype).float()


def correlation(a,b):
    if np.std(a)<1e-10 or np.std(b)<1e-10:return None
    return float(np.corrcoef(a,b)[0,1])


def ranks(a):
    _,inverse,counts=np.unique(a,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-.5*(counts+1))[inverse]


def fit(rt,cache,shuffled):
    rows=[cache[i] for i in range(len(cache))]
    def read(k):return torch.cat([r[k] for r in rows]).to(rt.device)
    xs,caption,off,positive=(read(k) for k in ('latent','embedding','neutral','positive'))
    time=torch.tensor([r['timestep'] for r in rows],device=rt.device)
    per_scene=8;n=len(rows)//per_scene
    cond=caption[::per_scene]
    assert n==64 and torch.equal(caption,cond.repeat_interleave(per_scene,0))
    edits=(positive-off).reshape(n,per_scene,*off.shape[1:])
    if shuffled:
        order=np.random.default_rng(SEED+561).permutation(n)
        donors=np.empty_like(order);donors[order]=np.roll(order,1)
        edits=edits[torch.as_tensor(donors,device=rt.device)]
        positive=off+edits.flatten(0,1)
    observed=edits[:,1].square().sum(1).flatten(1).gt(0).double().cpu().numpy()
    x=cond.flatten(1).cpu().double().numpy()
    tree,depth,errors=choose(x,observed,np.random.default_rng(SEED+983))
    mask=mask_for(tree,cond)
    delta=nn.Parameter(torch.zeros_like(cond[0]))
    log_amp=nn.Parameter(torch.zeros(1,device=rt.device))
    free=nn.Parameter(torch.zeros(n,device=rt.device))
    opt=torch.optim.AdamW((delta,log_amp,free),lr=.03)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS)
    gen=torch.Generator().manual_seed(SEED+717)
    trace=[]
    for i in range(STEPS):
        start=(32*i)%len(rows)
        if start==0: order=torch.randperm(len(rows),generator=gen).to(rt.device)
        ix=order[start:start+32];ids=ix//per_scene
        gains=(free-free.mean())[ids].exp().view(-1,1,1)
        move=rt.predict(xs[ix],time[ix],caption[ix].float()+gains*delta)-off[ix]
        pred=(off[ix]+log_amp.exp()*mask[ids]*move).to(rt.dtype).float()
        loss=(pred-positive[ix]).square().mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite nuisance fit')
        opt.zero_grad(set_to_none=True)
        loss.backward();opt.step();schedule.step()
        if i==0 or (i+1)%25==0:trace.append([i+1,loss.item()])
    u=(free-free.mean()).detach().cpu().double().numpy()
    model,oof=nested_gate(x,u,SEED+769)
    ratio=float(1-np.sum((u-oof)**2)/max(np.sum((u-u.mean())**2),1e-15))
    summary=dict(tree_depth=depth,tree_cv=errors,training_trace=trace,log_gain_mean=float(u.mean()),
                 log_gain_sd=float(u.std()),oof_log_correlation=correlation(u,oof),oof_r2=ratio,
                 trained_displacement_norm=delta.norm().item(),trained_field_scale=log_amp.exp().item(),
                 selected_regularization=model['penalty_ratio'],nonzero_features=int(np.count_nonzero(model['weight'])))
    return FittedEdit(delta,log_amp,model),tree,u,summary


@torch.no_grad()
def run_eval(rt,model,tree,cal,test,scale):
    curve=evaluate(rt,model,tree,cal,scale,DIALS)
    best=max(curve,key=lambda x:(x['score'],-x['strength']))
    rank=DIALS.index(best['strength'])
    a,b=DIALS[max(rank-1,0)],DIALS[min(rank+1,len(DIALS)-1)]
    # Secondary local scalar search on calibration only. Retain the original
    # discrete dial and score as the primary result.
    for _ in range(4):
        inner=(a+(b-a)/3,a+2*(b-a)/3)
        pts=evaluate(rt,model,tree,cal,scale,inner)
        if pts[0]['score']>=pts[1]['score']:b=inner[1]
        else:a=inner[0]
        curve_secondary=[best,*pts]
        best=max(curve_secondary,key=lambda x:(x['score'],-x['strength']))
    discrete=max(curve,key=lambda x:(x['score'],-x['strength']))
    p,s,unit=evaluate(rt,model,tree,test,scale,(discrete['strength'],best['strength'],1.))
    return p,s,unit


def main(folder,effect):
    folder.mkdir(parents=True,exist_ok=True)
    rt=runtime(SEED,'cpu')
    train,cal,test=(Scenes.make(SEED+off,n,rt.device,effect) for off,n in ((10000,64),(20000,64),(30000,128)))
    scale,*_=train_scale(rt,train,effect)
    with TemporaryDirectory() as temp:
        cache,_,_=training_cache(Path(temp)/'fields',rt,SEED+10000,teacher_id=effect,
                    scene_batch=(train.x,train.tokens,train.tokens+train.shift,train.group),teacher_field=train.predictor(rt,1.,scale))
        for arm in ('paired-fields','unrelated-fields'):
            out=folder/arm;out.mkdir(exist_ok=True)
            if (out/'result.json').exists():
                d=json.loads((out/'result.json').read_text())
                assert d['effect']==effect and d['arm']==arm and d['seed']==SEED and d['steps']==STEPS
                assert all(hashlib.sha256((out/k).read_bytes()).hexdigest()==v for k,v in d['archive'].items())
                continue
            model,tree,u,summary=fit(rt,cache,arm=='unrelated-fields')
            primary,secondary,unit=run_eval(rt,model,tree,cal,test,scale)
            # Teacher magnitudes and displacement first enter the diagnostic
            # comparison after the two stages and their CV decisions are frozen.
            fitted=np.exp(predict_gate(model.gate,test.tokens.flatten(1).double().numpy()))
            true=test.gate.double().numpy()
            summary.update(train_nuisance_teacher_corr=correlation(np.exp(u),train.gate.double().numpy()),
                           heldout_gain_pearson=correlation(fitted,true),heldout_gain_spearman=correlation(ranks(fitted),ranks(true)),
                           displacement_norm_ratio=model.delta.norm().item()/test.shift[0].norm().item())
            atomic_json(out/'tree.json',tree_json(tree))
            gate={k:(v.tolist() if isinstance(v,np.ndarray) else float(v)) for k,v in model.gate.items()}
            atomic_json(out/'gate.json',gate)
            save_file(dict(delta=model.delta,log_amp=model.log_amp,train_log_gain=torch.from_numpy(u)),str(out/'parameters.safetensors'))
            hashes={k:hashlib.sha256((out/k).read_bytes()).hexdigest() for k in ('tree.json','gate.json','parameters.safetensors')}
            atomic_json(out/'result.json',dict(protocol=PROTOCOL,method='supervised diagnostic, no promotion',seed=SEED,effect=effect,arm=arm,
                        steps=STEPS,batch=32,primary=primary,secondary_refined=secondary,unit=unit,fit=summary,archive=hashes))
            print(effect,arm,primary['score'],summary,flush=True)
    rt.mixer.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--effect',required=True,choices=EFFECTS)
    args=p.parse_args()
    main(args.folder.resolve(),args.effect)

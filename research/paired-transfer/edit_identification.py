"""Fit a shared edit and a caption-dependent magnitude from native training field pairs."""
import argparse
from pathlib import Path
import hashlib
import json
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file

from effect_trials import EFFECTS, Scenes, response_diagnostics, train_scale
from field_information import choose, predict
from located_score import PROTOCOL, pair_score, references
from toy import GAINS, atomic_json, runtime, training_cache, trajectory

STEPS = 448
SEED = 22003


class SharedEdit(nn.Module):
    def __init__(self):
        super().__init__()
        self.delta=nn.Parameter(torch.zeros(4,16))
        self.log_amplitude=nn.Parameter(torch.zeros(1))
        self.gate=nn.Sequential(nn.Linear(64,8),nn.SiLU(),nn.Linear(8,1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def field(self,rt,x,t,caption,mask,dose,neutral=None):
        base=rt.predict(x,t,caption) if neutral is None else neutral
        gate=self.gate(caption.flatten(1)).exp().view(-1,1,1)
        moved=rt.predict(x,t,caption.float()+dose*gate*self.delta)
        return (base+self.log_amplitude.exp()*mask*(moved-base)).to(rt.dtype).float()


def tree_json(node):
    if isinstance(node,tuple):
        return dict(feature=node[0],threshold=node[1],left=tree_json(node[2]),right=tree_json(node[3]))
    return dict(leaf=node.tolist())


def mask_for(tree,caption):
    predictions=predict(tree,caption.detach().cpu().flatten(1).numpy())>.5
    return torch.from_numpy(predictions).reshape(-1,1,1,4,4).to(caption)


def fit(rt,cache,seed,shuffled,steps):
    # Only public training rows and their neutral embeddings enter this function.
    rows=[cache[i] for i in range(len(cache))]
    def tensor(k):
        return torch.cat([r[k] for r in rows]).to(rt.device)
    texts,latents,base,y=(tensor(k) for k in ('embedding','latent','neutral','positive'))
    times=torch.tensor([r['timestep'] for r in rows],device=rt.device)
    distinct=64
    nrows=len(rows)//distinct
    assert nrows==8 and all(rows[i*nrows]['row']['id']==f'scene-{i}' for i in range(distinct))
    aligned=texts[::nrows]
    assert torch.equal(aligned.repeat_interleave(nrows,0),texts)
    edits=(y-base).reshape(distinct,nrows,*base.shape[1:])
    if shuffled:
        rng=np.random.default_rng(seed+561)
        order=rng.permutation(distinct)
        donors=np.empty_like(order)
        donors[order]=np.roll(order,1)
        edits=edits[torch.as_tensor(donors,device=rt.device)]
        y=base+edits.flatten(0,1)
    labels=edits[:,1].square().sum(1).flatten(1).gt(0).double().cpu().numpy()
    tree,depth,cv=choose(aligned.cpu().flatten(1).numpy(),labels,np.random.default_rng(seed+983))
    masks=mask_for(tree,aligned).repeat_interleave(nrows,0)
    torch.manual_seed(seed+2300)
    model=SharedEdit().to(rt.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
    order_rng=torch.Generator().manual_seed(seed+718)
    history=[]
    for step in range(steps):
        offset=(2*step)%len(rows)
        if offset==0:
            order=torch.randperm(len(rows),generator=order_rng).to(rt.device)
        ix=order[offset:offset+2]
        field=model.field(rt,latents[ix],times[ix],texts[ix],masks[ix],1.,base[ix])
        loss=(field-y[ix]).square().mean()
        if not torch.isfinite(loss):
            raise ValueError('Non-finite field regression')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step+1)%64==0:
            history.append([step+1,loss.item()])
    return model,tree,dict(depth=depth,cv=cv,training_field_mse=history)


@torch.no_grad()
def evaluate(rt,model,tree,data,scale,gains):
    # Teacher references become available to the scorer after fitting.
    panel=data.panel(rt,scale)
    refs=references(rt,data,scale,panel)
    mask=mask_for(tree,data.tokens)
    outputs={}
    def at(d):
        if d not in outputs:
            def field(x,t,caption):
                return model.field(rt,x,t,caption,mask,d)
            outputs[d]=trajectory(rt,data.x,data.tokens,predict=field)[1]
        return outputs[d]
    return [dict(strength=g,**pair_score(panel,refs,data.mask,at(g/2),at(g)),
                 diagnostics=response_diagnostics(panel[3],panel[5],at(g),data.mask)) for g in gains]


def run(folder,effect,device,steps=STEPS):
    folder.mkdir(parents=True,exist_ok=True)
    rt=runtime(SEED,device)
    train,cal,held=(Scenes.make(SEED+offset,n,rt.device,effect) for offset,n in ((10000,64),(20000,64),(30000,128)))
    scale,*_=train_scale(rt,train,effect)
    try:
        with TemporaryDirectory() as temp:
            cache,_,_=training_cache(Path(temp)/'training',rt,SEED+10000,teacher_id=effect,
                scene_batch=(train.x,train.tokens,train.tokens+train.shift,train.group),teacher_field=train.predictor(rt,1.,scale))
            for arm in ('paired-fields','unrelated-fields'):
                dest=folder/arm
                dest.mkdir(exist_ok=True)
                if (dest/'result.json').exists():
                    saved=json.loads((dest/'result.json').read_text())
                    assert saved['steps']==steps and saved['effect']==effect and saved['seed']==SEED
                    assert hashlib.sha256((dest/'weights.safetensors').read_bytes()).hexdigest()==saved['weights_sha256']
                    assert hashlib.sha256((dest/'tree.json').read_bytes()).hexdigest()==saved['tree_sha256']
                    continue
                model,tree,details=fit(rt,cache,SEED,arm=='unrelated-fields',steps)
                curve=evaluate(rt,model,tree,cal,scale,(*GAINS,6.,7.,8.,9.,10.))
                dial=max(curve,key=lambda c:(c['score'],-c['strength']))['strength']
                selected,unit=evaluate(rt,model,tree,held,scale,(dial,1.))
                weights=dest/'weights.safetensors'
                save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(weights))
                atomic_json(dest/'tree.json',tree_json(tree))
                sums=dict(weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                          tree_sha256=hashlib.sha256((dest/'tree.json').read_bytes()).hexdigest())
                atomic_json(dest/'result.json',dict(arm=arm,method='supervised diagnostic only',protocol=PROTOCOL,
                            effect=effect,seed=SEED,steps=steps,batch=2,lr=.01,selected=selected,unit=unit,calibration=curve,
                            fit_details=details,**sums))
                print(effect,arm,selected['score'],selected['diagnostics']['mean_cosine'],flush=True)
    finally:
        rt.mixer.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--effect',choices=EFFECTS,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--steps',type=int,default=STEPS)
    args=p.parse_args()
    run(args.folder,args.effect,args.device,args.steps)

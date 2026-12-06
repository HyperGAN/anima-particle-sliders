"""Supervised information diagnostic. Learn where the cached fields differ from neutral captions alone."""
from pathlib import Path
import argparse
import hashlib,json
from statistics import fmean
import numpy as np
import torch
from dataclasses import replace
from effect_trials import Scenes,train_scale
from located_score import pair_score,references
from toy import runtime,trajectory,atomic_json

def fit(x,y,depth):
    # Squared-error CART over every caption feature. Each leaf predicts sixteen
    # site labels, without grid coordinates or a specified token, split or threshold.
    average=y.mean(0)
    if not depth or len(x)<4 or (y==y[0]).all():
        return average
    best=None
    for j in range(x.shape[1]):
        order=np.argsort(x[:,j],kind='stable')
        v=x[order,j]
        idx=np.arange(2,len(x)-1)
        idx=idx[v[idx-1]<v[idx]]
        if not len(idx):continue
        sums=y[order].cumsum(0)
        l=sums[idx-1];r=sums[-1]-l
        rank=(l*l).sum(1)/idx + (r*r).sum(1)/(len(x)-idx)
        n=int(np.argmax(rank));k=idx[n]
        if best is None or rank[n]>best[0]:
            best=(rank[n],j,(float(v[k-1])+float(v[k]))/2)
    if best is None:return average
    _,feature,cut=best;left=x[:,feature]<=cut
    return (feature,cut,fit(x[left],y[left],depth-1),fit(x[~left],y[~left],depth-1))

def predict(tree,x):
    if not isinstance(tree,tuple):return np.broadcast_to(tree,(len(x),len(tree)))
    j,t,l,r=tree
    return np.where((x[:,j]<=t)[:,None],predict(l,x),predict(r,x))

def choose(x,y,rng):
    folds=np.array_split(rng.permutation(len(x)),4)
    errors=[]
    for d in (1,2,3,4):
        missed=0
        for i,test in enumerate(folds):
            keep=np.concatenate([f for k,f in enumerate(folds) if k!=i])
            p=predict(fit(x[keep],y[keep],d),x[test])>.5
            missed+=(p!=y[test]).sum()
        errors.append(int(missed))
    depth=1+int(np.argmin(errors))
    return fit(x,y,depth),depth,errors

@torch.no_grad()
def case(seed):
    rt=runtime(seed,'cpu')
    train=Scenes.make(seed+10000,64,rt.device,'quadrant')
    held=Scenes.make(seed+30000,128,rt.device,'quadrant')
    scale,*_=train_scale(rt,train,'quadrant')
    path,_=trajectory(rt,train.x,train.tokens)
    x,off=path[1]
    target=train.predictor(rt,1.,scale)(x,650.,None)
    power=(target.float()-off.float()).square().sum(1).flatten(1)
    y=(power>0).double().numpy()
    tx=train.tokens.flatten(1).numpy();hx=held.tokens.flatten(1).numpy()
    rng=np.random.default_rng(seed+421);shuffled=rng.permutation(len(tx))
    panel=held.panel(rt,scale);ref=references(rt,held,scale,panel)
    methods={}
    for name,labels in [('paired-fields',y),('unrelated-fields',y[shuffled])]:
        tree,depth,cv=choose(tx,labels,np.random.default_rng(seed+983))
        mask=torch.as_tensor(predict(tree,hx)>.5).reshape_as(held.mask).to(held.mask)
        # Train is now frozen. Only the evaluator reads the true held-out mask and caption edit.
        observed=replace(held,mask=mask)
        def at(d):
            return trajectory(rt,held.x,held.tokens,predict=observed.predictor(rt,d,scale))[1]
        native=pair_score(panel,ref,held.mask,at(.5),at(1.))['score']
        same=(mask==held.mask).flatten(1)
        methods[name]=dict(depth=depth,cv_missed_sites_by_depth=cv,exact_masks=int(same.all(1).sum()),scenes=len(hx),
                           heldout_site_accuracy=same.float().mean().item(),score_with_privileged_edit=native)
    rt.mixer.close()
    return dict(seed=seed,observed_nonzero_sites_per_training_row=sorted(set(y.sum(1).tolist())),methods=methods)

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    rows=[case(s) for s in (32443,32531,32647)]
    out=dict(scope='quadrant information diagnostic; training uses observed field changes; evaluation supplies the exact edit at dial 1',
             source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows)
    atomic_json(args.output,out)
    print(json.dumps(rows),flush=True)

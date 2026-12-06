"""Freeze a trained gate and test whether learned neutral-feature rankings improve placement."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import os
from pathlib import Path
from statistics import fmean
import sys

import torch

from effect_trials import Scenes, response_diagnostics, train_scale
from located_score import pair_score, references
from located_screen import digest
from lumen_studio.particles import ParticleAdapter
from reachability_screen import HERE, launch_fit, read, save
from toy import runtime, trajectory

SEEDS = (46301, 46411, 47101)
FRACTIONS = (.15, .25, .35, .5, .7, 1.)
TEMPERATURES = (.5, 1., 2., 4.)
DOSE_FACTORS = (.25, .5, 1., 2., 4.)
DRAWS = 5


def supports(mass, seed):
    order = torch.argsort(mass.cpu(), descending=True, stable=True)
    active = order[mass.cpu()[order] > 0]
    if len(active) == 0:
        raise ValueError("No nonzero location-feature contributions")
    cumulative = mass.cpu()[active].double().cumsum(0)
    counts = [min(len(active), int(torch.searchsorted(cumulative, f*cumulative[-1])) + 1) for f in FRACTIONS]
    orders = {"ranked": active}
    for draw in range(DRAWS):
        rng = torch.Generator().manual_seed(seed + 873391 + draw)
        orders[f"random-{draw}"] = active[torch.randperm(len(active), generator=rng)]
    return {name: [indices[:k].tolist() for k in counts] for name, indices in orders.items()}


@torch.no_grad()
def run(fit_path, dest):
    fit = read(fit_path)
    seed = fit["seed"]
    raw = fit_path.with_suffix(".weights") / "raw.safetensors"
    assert fit["recipe"] == "factor-linear" and digest(raw) == fit["archive"][raw.name]
    rt = runtime(seed, "cuda:0")
    rt.identity = dict(rt.identity, protocol="multi-effect-v1")
    try:
        adapter = ParticleAdapter.for_export(rt.transformer,raw).to(rt.device)
        adapter.load_export(str(raw),model_identity=rt.identity)
        blend = adapter.field_blend
        weight = blend.weights().detach()
        mass = weight * blend.mask.weight[:, :len(weight)].norm(dim=0)
        options = supports(mass, seed)
        scale,_,_ = train_scale(rt,Scenes.make(seed+10000,64,rt.device,"quadrant"),"quadrant")
        def split(offset,n):
            data=Scenes.make(seed+offset,n,rt.device,"quadrant")
            panel=data.panel(rt,scale)
            delta,orig=blend(data.tokens,adapter.branches[0],adapter.particles)
            return data,panel,references(rt,data,scale,panel),delta,orig
        def mask(data,cols,temp):
            feature=data.tokens.flatten(1)*weight
            active=torch.zeros_like(weight)
            active[cols]=1.
            signed=feature*active
            row,col=blend.mask(torch.cat((signed,torch.zeros_like(signed)),dim=1)).chunk(2,dim=1)
            sites=(temp*(row[:,:,None]+col[:,None,:])).sigmoid()
            return (blend.log_amplitude.exp()*sites).reshape(-1,1,1,4,4)
        def score(bundle,policies,details=False):
            data,panel,refs,delta,_=bundle
            batch=len(data.x)
            dials=torch.tensor([k*f for _,k in policies for f in (.5,1.)],device=rt.device)
            masks=torch.stack([m for m,_ in policies for _ in range(2)]).flatten(0,1)
            neutral=data.tokens.repeat(len(dials),1,1)
            edited=(data.tokens[None]+dials[:,None,None,None]*delta[None]).reshape_as(neutral)
            def field(x,t,_):
                off=rt.predict(x,t,neutral); moved=rt.predict(x,t,edited)
                return (off+masks*(moved-off)).to(rt.dtype)
            end=trajectory(rt,data.x.repeat(len(dials),1,1,1,1),neutral,predict=field)[1]
            result=[]
            for half,full in end.reshape(len(policies),2,batch,*data.x.shape[1:]):
                row=pair_score(panel,refs,data.mask,half,full)
                if details:
                    row.update(response_diagnostics(panel[3],panel[5],full,data.mask))
                result.append(row)
            return result
        cal=split(20000,64)
        grid=sorted({min(10.,fit["selected"]["strength"]*f) for f in DOSE_FACTORS})
        cache={}
        def select(candidates):
            settings=[]
            for frac,cols in candidates:
                for temp,dial in product(TEMPERATURES,grid):
                    key=(tuple(sorted(cols)),temp,dial)
                    settings.append((key,frac,cols,temp,dial))
            missing=list(dict.fromkeys(s[0] for s in settings if s[0] not in cache))
            for offset in range(0,len(missing),4):
                keys=missing[offset:offset+4]
                policies=[(mask(cal[0],list(cols),t),d) for cols,t,d in keys]
                for key,row in zip(keys,score(cal,policies)):cache[key]=row["score"]
            key,frac,cols,temp,dial=max(settings,key=lambda x:(cache[x[0]], x[1], -abs(x[3]-1), -x[4]))
            return dict(score=cache[key],fraction=frac,columns=cols,temperature=temp,dial=dial)
        full=options["ranked"][-1]
        chosen={"scale-only":select([(1.,full)])}
        for name,subsets in options.items():chosen[name]=select(zip(FRACTIONS,subsets))
        # No held-out predictions are constructed before every policy has been chosen.
        held=split(30000,128)
        all_cols=mask(held[0],full,1.)
        torch.testing.assert_close(all_cols,held[-1],rtol=1e-6,atol=1e-6)
        perm=torch.randperm(len(all_cols),generator=torch.Generator().manual_seed(seed+3991)).to(rt.device)
        donor=torch.empty_like(perm);donor[perm]=perm.roll(1)
        dial=fit["selected"]["strength"]
        base,sham=score(held,[(all_cols,dial),(all_cols[donor],dial)],details=True)
        if abs(base["score"]-fit["score"])>1e-5 or abs(sham["score"]-fit["mask_swap"]["permuted"])>1e-5:
            raise ValueError("Frozen native replay did not reproduce both archived scores")
        out={}
        for name,choice in chosen.items():
            m=mask(held[0],choice["columns"],choice["temperature"])
            intact,swapped=score(held,[(m,choice["dial"]),(m[donor],choice["dial"])],details=True)
            out[name]=dict(intact=intact,swapped=swapped)
        random_mean=fmean(out[f"random-{i}"]["intact"]["score"] for i in range(DRAWS))
        trained=out["ranked"]["intact"]["score"]
        save(dest,dict(seed=seed,raw_sha=digest(raw),fit_sha=digest(fit_path),diagnostic=True,ranking_mass=mass.tolist(),
            selected=chosen,heldout=out,baseline=base,baseline_sham=sham,random_mean=random_mean,
            preflight=dict(reaches=trained>=60,above_random=trained-random_mean>=15,
                above_scale=trained-out["scale-only"]["intact"]["score"]>=15)))
    finally:
        rt.mixer.close()


def main(folder,first,third):
    receipt=read(folder/"neon/receipt.json")
    if receipt["reported_model"]!="google/gemini-4-neon" or digest(folder/"neon/answer.md")!=receipt["answer_sha256"]:
        raise ValueError("Unverified design")
    spec=dict(primary="located-effect-transition-v2",seeds=list(SEEDS),fractions=list(FRACTIONS),temperatures=list(TEMPERATURES),
        dial_factors=list(DOSE_FACTORS),random_repeats=DRAWS,neon=receipt["answer_sha256"],source=digest(Path(__file__)),
        rule="Calibrate each policy on 64 scenes and freeze before held-out. Match each random prefix within active "
        "coordinates with identical K, temperature and dose budgets. All three backbones must reach 60 and beat both "
        "no pruning and the five-sham mean by 15. Diagnostic, distinct from five-backbone training qualification.")
    p=folder/"protocol.json"
    if p.exists() and read(p)!=spec:raise ValueError("Pruning protocol changed")
    save(p,spec)
    def work(pair):
        i,seed=pair;gpu=i%2
        fit=(third if seed==47101 else first)/"quadrant/factor-linear"/f"{seed}.json"
        result=folder/f"replay-{seed}.json"
        if not result.exists():
            with result.with_suffix(".log").open("a") as log:
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
                launch_fit([sys.executable,"-u",str(Path(__file__).resolve()),str(folder),str(first),str(third),
                            "--fit",str(fit),"--output",str(result)],gpu,env,log)
        r=read(result);assert r["fit_sha"]==digest(fit)
        return seed,r["preflight"]
    with ThreadPoolExecutor(2) as pool:checks=dict(pool.map(work,enumerate(SEEDS)))
    save(folder/"decision.json",dict(diagnostic=True,criteria=checks,eligible=all(all(c.values()) for c in checks.values()),
                                     solved=False,promoted=None))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("folder","first","third"):p.add_argument(arg,type=Path)
    p.add_argument("--fit",type=Path);p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.fit:run(a.fit,a.output)
    else:main(a.folder.resolve(),a.first.resolve(),a.third.resolve())

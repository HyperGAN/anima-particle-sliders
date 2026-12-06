"""Test frozen spatial masks at the archived dial with temperature selected on calibration only."""
import argparse
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os
import sys

import torch

from effect_trials import Scenes, response_diagnostics, train_scale
from located_score import references, scene_values
from located_screen import digest
from lumen_studio.particles import ParticleAdapter
from reachability_screen import HERE, launch_fit, read, save
from toy import runtime, trajectory, VARIATION

ARMS=("factor-linear","factor-sparse","factor-donor")
SEEDS=(46301,46411)
TEMPERATURES=(1,2,4,8)


def sharpen(mask,temperature):
    if temperature==1:
        return mask
    flat=mask.flatten(1)
    probs=(temperature*flat.clamp_min(torch.finfo(flat.dtype).tiny).log()).softmax(1)
    return (probs*flat.sum(1,keepdim=True)).reshape_as(mask)


@torch.no_grad()
def case(fitpath,dest):
    fit=read(fitpath);weights=fitpath.with_suffix(".weights")/"raw.safetensors"
    assert fit["effect"]=="quadrant" and fit["steps"]==448 and digest(weights)==fit["archive"][weights.name]
    seed=fit["seed"];dial=fit["selected"]["strength"]
    rt=runtime(seed,"cuda:0");rt.identity=dict(rt.identity,protocol="multi-effect-v1")
    try:
        adapter=ParticleAdapter.for_export(rt.transformer,weights).to(rt.device)
        adapter.load_export(str(weights),model_identity=rt.identity)
        rt.mixer.add(VARIATION,adapter)
        def panel(offset,n):
            data=Scenes.make(seed+offset,n,rt.device,"quadrant")
            target=data.panel(rt,scale)
            ref=references(rt,data,scale,target)
            delta,mask=adapter.field_blend(data.tokens,adapter.branches[0],adapter.particles)
            return data,target,ref,delta,mask
        def evaluate(p,mask,*,with_strata=False):
            data,target,ref,delta,original=p
            def at(dose):
                edited=data.tokens.float()+dose*delta
                def predict(x,t,_):
                    base=rt.predict(x,t,data.tokens);shifted=rt.predict(x,t,edited)
                    return (base+mask*(shifted-base)).to(rt.dtype)
                return trajectory(rt,data.x,data.tokens,predict=predict)[1]
            half,full=at(dial/2),at(dial)
            half_score=scene_values(target[3],target[4],half,ref[0],data.mask)[0]
            full_score=scene_values(target[3],target[5],full,ref[1],data.mask)[0]
            scores=100*(half_score+2*full_score)/3
            info=dict(score=scores.mean().item())
            if with_strata:
                def quadrant(m):
                    return m[:,0,0].reshape(len(m),2,2,2,2).mean((2,4)).flatten(1).argmax(1)
                right=quadrant(original)==quadrant(data.mask)
                info.update(in_region=response_diagnostics(target[3],target[5],full,data.mask)["output_energy_in_region"],
                            correct=int(right.sum()),scenes=len(right),
                            score_correct=scores[right].mean().item() if right.any() else None,
                            score_incorrect=scores[~right].mean().item() if (~right).any() else None)
            return info
        scale,*_=train_scale(rt,Scenes.make(seed+10000,64,rt.device,"quadrant"),"quadrant")
        with rt.mixer.scales({}):
            calibration=panel(20000,64)
            curve={t:evaluate(calibration,sharpen(calibration[-1],t))["score"] for t in TEMPERATURES}
            best=max(TEMPERATURES,key=lambda t:(curve[t],-t))
            held=panel(30000,128);original=held[-1]
            # Use exactly the archived mask-reassignment ordering.
            generator=torch.Generator().manual_seed(seed+3991)
            permutation=torch.randperm(len(original),generator=generator)
            donor=torch.empty_like(permutation);donor[permutation]=permutation.roll(1)
            donor=donor.to(rt.device)
            rows={}
            for name,t in dict(baseline=1,selected=best).items():
                mask=sharpen(original,t)
                torch.testing.assert_close(mask.flatten(1).sum(1),original.flatten(1).sum(1),rtol=1e-5,atol=1e-5)
                rows[name]=dict(intact=evaluate(held,mask,with_strata=True),permuted=evaluate(held,mask[donor])["score"])
            assert abs(rows["baseline"]["intact"]["score"]-fit["score"])<1e-5
            assert abs(rows["baseline"]["permuted"]-fit["mask_swap"]["permuted"])<1e-5
            true=held[0].mask
            oracle=true*(original.flatten(1).sum(1)/true.flatten(1).sum(1)).reshape(-1,1,1,1,1)
            ceiling=evaluate(held,oracle,with_strata=True)
        save(dest,dict(recipe=fit["recipe"],seed=seed,scope="frozen diagnostic",raw=digest(weights),fit=digest(fitpath),
             archived_dial=dial,temperature=best,calibration=curve,heldout=rows,mass_matched_oracle_location=ceiling))
    finally:rt.mixer.close()


def manage(folder,previous):
    spec=dict(primary="located-effect-transition-v2",diagnostic=True,effects=["quadrant"],dev=list(SEEDS),
              arms=list(ARMS),grid=list(TEMPERATURES),dial="archived unchanged",neon=digest(folder/"neon/answer.md"),
              gate="Both seeds must select T>1 for factor-linear. Require >=15 held-out intact gain over T1, >=10 increase in the intact-minus-permuted gap, and <=2 intact-minus-permuted gap for the donor at its own selected temperature.",
              source={p.name:digest(p) for p in (Path(__file__),HERE/"located_score.py",HERE/"effect_trials.py",HERE/"shared_displacement_probe.py",HERE/"toy.py")})
    proto=folder/"protocol.json"
    if proto.exists() and read(proto)!=spec:raise ValueError("Different mask-concentration rules")
    save(proto,spec)
    if (folder/"decision.json").exists():return
    def work(index):
        arm=ARMS[index];gpu=index%2
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
        for seed in SEEDS:
            source=previous/"quadrant"/arm/f"{seed}.json"
            dest=folder/"replays"/arm/f"{seed}.json";dest.parent.mkdir(parents=True,exist_ok=True)
            while not source.is_file():time.sleep(15)
            if not dest.exists():
                with dest.with_suffix(".log").open("a") as log:
                    launch_fit([sys.executable,"-u",str(Path(__file__).resolve()),str(folder),str(previous),
                                "--fit",str(source),"--dest",str(dest)],gpu,env,log)
            q=read(dest);assert q["fit"]==digest(source) and q["raw"]==read(source)["archive"]["raw.safetensors"]
            print(arm,seed,q["temperature"],q["heldout"]["selected"]["intact"]["score"],flush=True)
    with ThreadPoolExecutor(3) as pool:list(pool.map(work,range(3)))
    rows={a:{s:read(folder/"replays"/a/f"{s}.json") for s in SEEDS} for a in ARMS}
    def gap(v):return v["intact"]["score"]-v["permuted"]
    def passes(s):
        row=rows[ARMS[0]][s];base,chosen=(row["heldout"][x] for x in ("baseline","selected"))
        return (row["temperature"]>1 and chosen["intact"]["score"]-base["intact"]["score"]>=15 and
                gap(chosen)-gap(base)>=10 and gap(rows["factor-donor"][s]["heldout"]["selected"])<=2)
    save(folder/"decision.json",dict(rows=rows,eligible=all(passes(s) for s in SEEDS),diagnostic=True,solved=False,promoted=None))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);p.add_argument("previous",type=Path)
    p.add_argument("--fit",type=Path);p.add_argument("--dest",type=Path)
    a=p.parse_args()
    if a.fit:case(a.fit,a.dest)
    else:manage(a.folder.resolve(),a.previous.resolve())

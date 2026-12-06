"""Separate spatial placement, physical gain and edit direction in an archived stock generator."""
import argparse
from pathlib import Path
import os
import sys
import time
import torch
import torch.nn.functional as F

from effect_trials import Scenes, response_diagnostics, train_scale
from located_score import references, pair_score
from located_screen import digest
from reachability_screen import HERE, launch_fit, read, save
from lumen_studio.particles import ParticleAdapter
from toy import runtime, trajectory, VARIATION, GAINS

SEEDS=(46301,46411)
CELLS=("intact","exact","true-location","true-gain","gain-inside","true-direction","shuffled-mask","random-direction")
GRID=tuple(sorted(set((*GAINS,6.,7.,8.,9.,10.))))
RANDOM_SEED=117709


def matched_direction(source, magnitude):
    direction=F.normalize(source.float().flatten(1),dim=1)
    return (direction*magnitude.flatten(1).norm(dim=1,keepdim=True)).reshape_as(magnitude)


@torch.no_grad()
def replay(fit_path,dest):
    fit=read(fit_path);seed=fit["seed"];dial=fit["selected"]["strength"]
    assert fit["recipe"]=="factor-linear" and fit["effect"]=="quadrant" and fit["steps"]==448
    raw=fit_path.with_suffix(".weights")/"raw.safetensors"
    assert digest(raw)==fit["archive"][raw.name]
    rt=runtime(seed,"cuda:0");rt.identity=dict(rt.identity,protocol="multi-effect-v1")
    try:
        adapter=ParticleAdapter.for_export(rt.transformer,raw).to(rt.device)
        adapter.load_export(str(raw),model_identity=rt.identity)
        rt.mixer.add(VARIATION,adapter)
        scale,*_=train_scale(rt,Scenes.make(seed+10000,64,rt.device,"quadrant"),"quadrant")

        def build(offset,n):
            data=Scenes.make(seed+offset,n,rt.device,"quadrant")
            panel=data.panel(rt,scale)
            refs=references(rt,data,scale,panel)
            delta,mask=adapter.field_blend(data.tokens,adapter.branches[0],adapter.particles)
            perm=torch.randperm(n,generator=torch.Generator().manual_seed(seed+3991)).to(rt.device)
            donor=torch.empty_like(perm); donor[perm]=perm.roll(1)
            random=torch.randn(1,4,16,generator=torch.Generator().manual_seed(RANDOM_SEED)).to(delta)
            truth=data.shift*data.gate[:,None,None]
            true_mask=scale*data.mask
            mass=mask.flatten(1).sum(1)/data.mask.flatten(1).sum(1)
            cells={
                "intact":(delta,mask),
                "exact":(truth,true_mask),
                "true-location":(delta,data.mask*mass.reshape(-1,1,1,1,1)),
                "true-gain":(matched_direction(delta,truth),true_mask),
                "gain-inside":(scale*matched_direction(delta,truth),data.mask),
                "true-direction":(matched_direction(truth,delta),mask),
                "shuffled-mask":(delta,mask[donor]),
                "random-direction":(matched_direction(random,delta),mask)}
            return data,panel,refs,cells

        def score(bundle,cell,dose):
            data,panel,refs,cells=bundle
            edit,mask=cells[cell]
            def at(k):
                shifted=data.tokens.float()+k*edit
                def field(x,t,_):
                    off=rt.predict(x,t,data.tokens);on=rt.predict(x,t,shifted)
                    return (off+mask*(on-off)).to(rt.dtype)
                return trajectory(rt,data.x,data.tokens,predict=field)[1]
            half,full=at(dose/2),at(dose)
            q=pair_score(panel,refs,data.mask,half,full)
            diag=response_diagnostics(panel[3],panel[5],full,data.mask)
            return dict(score=q["score"],half_inside=q["half_inside"],full_inside=q["full_inside"],
                        full_spill=q["full_spill"],in_region=diag["output_energy_in_region"],
                        cosine=diag["mean_cosine"],norm_ratio=diag["median_norm_ratio"])

        with rt.mixer.scales({}):
            cal=build(20000,64)
            prescribed={"intact":dial,"exact":1.,"true-gain":1.,"gain-inside":1.,"shuffled-mask":dial}
            selection={};curve={}
            for cell in CELLS:
                if cell in prescribed:
                    selection[cell]=prescribed[cell]
                else:
                    values={k:score(cal,cell,k)["score"] for k in GRID}
                    selection[cell]=max(GRID,key=lambda k:(values[k],-k));curve[cell]=values
            test=build(30000,128)
            rows={cell:score(test,cell,selection[cell]) for cell in CELLS}
            original,_=test[3]["intact"];true,_=test[3]["exact"]
            d=F.normalize(original.flatten(1),dim=1);ref=F.normalize(true.flatten(1),dim=1)
            summary=dict(caption_direction_cosine=(d*ref).sum(1).mean().item(),
                         learned_energy_in_changed_coordinates=(d.square()*(ref!=0)).sum(1).mean().item(),
                         median_learned_caption_norm_at_dial=(dial*original.flatten(1).norm(dim=1)).median().item(),
                         median_reference_norm=true.flatten(1).norm(dim=1).median().item())
        if abs(rows["intact"]["score"]-fit["score"])>1e-5 or abs(rows["shuffled-mask"]["score"]-fit["mask_swap"]["permuted"])>1e-5:
            raise ValueError("Intact or shuffled replay failed to reproduce its original held-out score")
        if rows["exact"]["score"]<99.99:raise ValueError("True teacher witness did not reproduce the target")
        s={k:v["score"] for k,v in rows.items()}
        flags=dict(placement_gap=abs(s["true-gain"]-s["gain-inside"])>15,
                   sparse_direction=s["true-gain"]<=65 and s["true-direction"]-s["intact"]>=15,
                   physical_gain=s["true-gain"]>=80 and s["true-gain"]-s["true-location"]>=15)
        save(dest,dict(seed=seed,raw=digest(raw),receipt=digest(fit_path),diagnostic=True,physical_mask_scale=scale,
                      calibration=curve,dials=selection,heldout=rows,caption=summary,criteria=flags))
    finally:rt.mixer.close()


def manage(folder,previous):
    spec=dict(primary="located-effect-transition-v2",seeds=list(SEEDS),cells=list(CELLS),grid=list(GRID),
              recipe="factor-linear",effect="quadrant",neon=digest(folder/"neon/answer.md"),
              rules="Intact and mask shuffle must exactly replay; true teacher >=99.99. True direction replacement preserves the learned per-scene displacement norms. True-gain uses true physical mask scale and caption norm with learned unit direction at d=1; gain-inside moves the same mask scale into caption. Forward dials selected solely on calibration where indicated. No oracle is a deployable generator.",
              source={p.name:digest(p) for p in (Path(__file__),HERE/"effect_trials.py",HERE/"located_score.py",HERE/"toy.py")})
    protocol=folder/"protocol.json"
    if protocol.exists() and read(protocol)!=spec:raise ValueError("Physical component protocol changed")
    save(protocol,spec);rows={}
    for i,seed in enumerate(SEEDS):
        fit=previous/"quadrant/factor-linear"/f"{seed}.json";dest=folder/f"replay-{seed}.json"
        while not fit.is_file():time.sleep(10)
        if not dest.exists():
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i%2))
            with dest.with_suffix(".log").open("a") as log:
                launch_fit([sys.executable,"-u",str(Path(__file__).resolve()),str(folder),str(previous),
                            "--fit",str(fit),"--dest",str(dest)],i%2,env,log)
        rows[seed]=read(dest)
        assert rows[seed]["receipt"]==digest(fit)
        print(seed,{k:round(v["score"],2) for k,v in rows[seed]["heldout"].items()},flush=True)
    save(folder/"decision.json",dict(rows=rows,diagnostic=True,solved=False,promoted=None))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);p.add_argument("previous",type=Path)
    p.add_argument("--fit",type=Path);p.add_argument("--dest",type=Path)
    a=p.parse_args()
    if a.fit:replay(a.fit,a.dest)
    else:manage(a.folder.resolve(),a.previous.resolve())

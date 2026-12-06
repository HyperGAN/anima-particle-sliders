"""Replay matched grid and single-gain RAWs on each original held-out scene."""
import argparse
import hashlib
from pathlib import Path
from statistics import fmean, median
import time

import torch
from effect_trials import Scenes, train_scale
from generator_rate_screen import DEV, FRESH, EFFECTS, record
from grid_rate_factorial import grid_result, path_for
from located_score import references, scene_values
from lumen_studio.particles import ParticleAdapter
from reachability_screen import read, save
from scalar_gain_screen import validate_generators
from toy import runtime, trajectory


def distribution(values):
    ordered = sorted(values)
    def quantile(p):
        return ordered[round(p*(len(ordered)-1))]
    return dict(n=len(ordered), mean=fmean(ordered), median=median(ordered), p10=quantile(.1),
                p90=quantile(.9), mean_abs=fmean(abs(v) for v in ordered),
                grid_higher=sum(v>0 for v in ordered), single_higher=sum(v<0 for v in ordered))


@torch.inference_mode()
def replay(paths, seed, effect, factor, device):
    grid, single = paths
    proofs = [grid_result(grid, seed, effect, factor), record(single, seed, effect, f"scalar-{factor}x",448)]
    if any("score" not in r for r in proofs):
        return dict(seed=seed,effect=effect,factor=factor,receipts=proofs,status="diverged")
    validate_generators(single,grid)
    rt = runtime(seed,device)
    rt.identity=dict(rt.identity,protocol="multi-effect-v1")
    try:
        train,cal,held=(Scenes.make(seed+k,n,rt.device,effect) for k,n in ((10000,64),(20000,64),(30000,128)))
        sha=hashlib.sha256()
        for d in (train,cal,held):
            for x in (d.x,d.tokens,d.mask,d.gate):
                sha.update(x.cpu().numpy().tobytes())
        scale,_,_=train_scale(rt,train,effect)
        panel=held.panel(rt,scale)
        target_half,target_full=references(rt,held,scale,panel)
        off,half,full=panel[3:]
        scores={}
        outputs={}
        for label,path,proof in zip(("grid","single"), paths, proofs, strict=True):
            fit=read(path)
            if sha.hexdigest()!=proof["data"] or scale!=fit["train_norm"]["scale"] or proof["model"]!=rt.identity:
                raise ValueError("Reconstructed fields differ from the native fit")
            raw=path.with_suffix(".weights")/"raw.safetensors"
            adapter=ParticleAdapter.for_export(rt.transformer,raw).to(rt.device)
            adapter.load_export(raw,model_identity=rt.identity)
            rt.mixer.add(label,adapter)
            scores[label]={}
            outputs[label]={}
            for mode in ("unit","selected"):
                dial=fit[mode]["strength"]
                def at(dose):
                    with rt.mixer.scales({label:dose}):
                        return trajectory(rt,held.x,held.tokens)[1]
                one,two=at(dial/2),at(dial)
                a=scene_values(off,half,one,target_half,held.mask)[0]
                b=scene_values(off,full,two,target_full,held.mask)[0]
                values=(100*(a+2*b)/3).cpu().tolist()
                if abs(fmean(values)-fit[mode]["score"])>1e-6:
                    raise ValueError("Per-scene replay differs from the archived primary score")
                scores[label][mode]=dict(dial=dial,scores=values)
                outputs[label][mode]=two
        comparisons={}
        for mode in ("unit","selected"):
            diffs=[a-b for a,b in zip(scores["grid"][mode]["scores"],scores["single"][mode]["scores"],strict=True)]
            distance=(outputs["grid"][mode].double()-outputs["single"][mode].double()).square().sum()
            teacher=(full.double()-off.double()).square().sum()
            comparisons[mode]=dict(differences=diffs,distribution=distribution(diffs),
                                   output_difference_over_teacher_rms=(distance/teacher).sqrt().item())
        return dict(seed=seed,effect=effect,factor=factor,status="measured",receipts=proofs,
                    scores=scores,comparisons=comparisons)
    finally:
        rt.mixer.close()


def main(root,stage,output,device):
    fac=root/"cycle-grid-rate-factorial"
    rates=root/"cycle-scalar-rates"
    final=root/"cycle-grid-free-finalists"
    fresh=stage=="confirmation"
    while not (fac/(stage+"-evidence.json")).is_file():
        time.sleep(30)
    rows=[]
    for s in (FRESH if fresh else DEV):
        for e in EFFECTS:
            for f in (2,4):
                paths=[path_for(fac,rates,final,fresh,s,e,a) for a in (f"grid-{f}x",f"scalar-{f}x")]
                rows.append(replay(paths,s,e,f,device))
    summary={}
    for f in (2,4):
        for e in EFFECTS:
            group=[r for r in rows if r["factor"]==f and r["effect"]==e]
            for mode in ("unit","selected"):
                summary[f"{e}/{f}x/{mode}"]=None if any(r["status"]!="measured" for r in group) else distribution(
                    [v for r in group for v in r["comparisons"][mode]["differences"]])
    save(output,dict(stage=stage,sign="grid minus single gain",rows=rows,summary=summary,
                     scope="Descriptive paired scenes, grouped by backbone and effect. No refitting or strength search."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("stage",choices=("development","confirmation"))
    p.add_argument("output",type=Path)
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    main(a.root,a.stage,a.output,a.device)

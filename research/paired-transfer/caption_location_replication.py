"""Replicate the effect of moving a single teacher token on the two portable learning rates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from queue import Empty,Queue
from statistics import fmean
import sys

from caption_layout_transfer import (ARMS,COSMOS,FAMILIES,FIT_SEED,SCALAR_GAIN,check,compare_inputs,digest,
                                     files,matched,pilot,read,save)
from located_score import PROTOCOL
from reachability_screen import HERE,PRODUCT,launch_fit

SEEDS=(531119,532249,533321,534403,535529)
FIXED,MOVING="caption-last","caption-salient"
EFFECTS=(FIXED,MOVING)
BASE,TWO,FOUR=ARMS


def evidence(root,times):
    data={family:{} for family in FAMILIES}
    for seed in SEEDS:
        for family in FAMILIES:
            rows={}
            for effect in EFFECTS:
                cells={}
                for arm in ARMS:
                    path=files(root/family,seed,effect,arm)
                    row=check(path,seed,effect,arm,family,times)
                    placement=read(path.with_suffix(".placement.json"))
                    if placement["physical_gpu"] not in (0,1) or placement["receipt"]!=row.get("receipt",row.get("sha256")):
                        raise ValueError("The fit receipt differs from the actual placement record")
                    cells[arm]=dict(row,physical_gpu=placement["physical_gpu"])
                matched(cells)
                rows[effect]=cells
            for arm in ARMS:
                fixed,moving=rows[FIXED][arm],rows[MOVING][arm]
                if "score" in fixed and "score" in moving and (fixed["data"]!=moving["data"] or fixed["model"]!=moving["model"]
                     or fixed["teacher"]==moving["teacher"] or fixed["layout"]["heldout"]["sha256"]==moving["layout"]["heldout"]["sha256"]):
                    raise ValueError("Expected the same neutral panels and genuinely different teacher edits")
            data[family][str(seed)]=rows
        for effect in EFFECTS:
            for arm in ARMS:
                compare_inputs(data[FAMILIES[0]][str(seed)][effect][arm],data[FAMILIES[1]][str(seed)][effect][arm])
    return data


def summarize(data):
    families={}
    for family,rows in data.items():
        if any("score" not in v for c in rows.values() for cell in c.values() for v in cell.values()):
            families[family]=dict(complete=False)
            continue
        scores={e:{a:dict(mean=fmean(c[e][a]["score"] for c in rows.values()),unit=fmean(c[e][a]["unit_score"] for c in rows.values()),
                              wins_vs_base=sum(c[e][a]["score"]>c[e][BASE]["score"] for c in rows.values())) for a in ARMS} for e in EFFECTS}
        def gap(c,e,key):
            return c[e][FOUR][key]-c[e][TWO][key]
        interaction={s:gap(c,MOVING,"score")-gap(c,FIXED,"score") for s,c in rows.items()}
        unit_interaction={s:gap(c,MOVING,"unit_score")-gap(c,FIXED,"unit_score") for s,c in rows.items()}
        mean=fmean(interaction.values())
        wins=sum(v<0 for v in interaction.values())
        families[family]=dict(complete=True,scores=scores,interaction=interaction,interaction_mean=mean,
              negative_models=wins,unit_interaction_mean=fmean(unit_interaction.values()),replicates=mean<0 and wins>=4)
    supported={e:[a for a in (TWO,FOUR) if all(v.get("complete") and v["scores"][e][a]["mean"]>v["scores"][e][BASE]["mean"]
                         and v["scores"][e][a]["wins_vs_base"]>=4 for v in families.values())] for e in EFFECTS}
    return dict(families=families,supported_vs_base=supported,relative_rate_interaction_replicates=all(v.get("replicates",False) for v in families.values()))


def main(root,sources):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=dict(metric=PROTOCOL,seeds=list(SEEDS),families=list(FAMILIES),fit_seed=FIT_SEED,arms=list(ARMS),effects=list(EFFECTS),
            question="Does moving a global semantic edit between neutral caption tokens reduce the advantage of a higher generator learning rate? An interim comparison on the older model set suggested this possibility. Test it prospectively on five previously unused models and scenes per family. Only the teacher’s token placement differs between effects. Each fit uses 16 paired trajectories, 448 stock updates, the native ten-step schedule and Studio seed 1.",
            rule="For each frozen model compute (4x minus 2x on moving token) minus (4x minus 2x on fixed last token), using separately calibrated held-out scores. Replication requires a negative mean interaction and negative interactions on at least four of five backbones in each family. Also report the result at nominal strength and each rate against the shipped base by layout. A rate beats the base on a layout if its mean exceeds the base with four of five paired wins in each family.",
            source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"caption_layout_transfer.py",HERE/"effect_trials.py",HERE/"studio_trajectory_screen.py",
                   HERE/"toy.py",HERE/"located_score.py")})
        if (root/"protocol.json").exists() and read(root/"protocol.json")!=spec:
            raise ValueError("Registered fresh-model study changed")
        save(root/"protocol.json",spec)
        times=read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        prior=pilot(sources,times)
        if prior!=read(sources/"cycle-caption-layout-transfer/pilot.json"):
            raise ValueError("Different native pilot or underlying target layouts")
        queue=Queue()
        for seed in SEEDS:
            for e in EFFECTS:
                for family in FAMILIES:
                    for arm in ARMS:
                        queue.put((seed,e,family,arm))
        def worker(gpu):
            while True:
                try:
                    seed,e,family,arm=queue.get_nowait()
                except Empty:
                    return
                path=files(root/family,seed,e,arm)
                path.parent.mkdir(parents=True,exist_ok=True)
                placement=path.with_suffix(".placement.json")
                if placement.exists():
                    row=check(path,seed,e,arm,family,times)
                    if read(placement)["receipt"]!=row.get("receipt",row.get("sha256")):
                        raise ValueError("A completed placement record changed")
                    continue
                pending=path.with_suffix(".assigned.json")
                if not (path.exists() or path.with_suffix(".weights").exists() or path.with_suffix(".diverged.json").exists()):
                    save(pending,dict(physical_gpu=gpu))
                assigned=read(pending)["physical_gpu"]
                if not path.exists() and not path.with_suffix(".diverged.json").exists():
                    cmd=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--seed",str(seed),"--fit-seed",str(FIT_SEED),"--backbone",family,
                         "--effect",e,"--recipe","baseline" if arm==BASE else SCALAR_GAIN,"--steps","448","--training-scenes","16",
                         "--trajectory-schedule","studio10","--extended","--located","--output",str(path)]
                    if arm!=BASE:
                        cmd+=["--generator-rate-factor","2" if arm==TWO else "4"]
                    with path.with_suffix(".log").open("a") as log:
                        launch_fit(cmd,assigned,dict(os.environ,CUDA_VISIBLE_DEVICES=str(assigned),ANIMA_TOY_MAX_ACTIVE_FITS=str((3,7)[assigned])),log)
                row=check(path,seed,e,arm,family,times)
                save(placement,dict(physical_gpu=assigned,receipt=row.get("receipt",row.get("sha256"))))
        with ThreadPoolExecutor(10) as pool:
            jobs=[pool.submit(worker,gpu) for gpu in (0,1,1,0,1,1,0,1,1,1)]
            for j in jobs:
                j.result()
        data=evidence(root,times)
        save(root/"evidence.json",data)
        save(root/"decision.json",summarize(data))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("sources",type=Path)
    a=p.parse_args()
    main(a.root,a.sources)

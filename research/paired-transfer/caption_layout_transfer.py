"""Stress-test both frozen portable recipes with previously unseen teacher caption layouts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from statistics import fmean
import sys
import time
from functools import lru_cache

from effect_trials import CAPTION_LAYOUTS, SCALAR_GAIN, Scenes, layout_record
from generator_rate_screen import matched
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE, PRODUCT, launch_fit, read, save
from studio_fit_seed import ARMS, COSMOS, FAMILIES, FIT_SEED, SEEDS, UNET, checked_fit, compare_inputs, files


@lru_cache
def expected_layout(seed,effect):
    panels=(("exposed",10000,64,16),("calibration",20000,64,64),("heldout",30000,128,128))
    return {name:layout_record(Scenes.make(seed+offset,n,"cpu",effect),exposed) for name,offset,n,exposed in panels}


def check(path,seed,effect,arm,family,times,steps=448):
    row=checked_fit(path,seed,effect,arm,times,steps,backbone=family,fit_seed=FIT_SEED)
    if "score" in row and effect in CAPTION_LAYOUTS:
        observed=read(path)["teacher_caption_layout"]
        if observed!=expected_layout(seed,effect):
            raise ValueError("Training or held-out teacher caption layout differs")
        for values in observed.values():
            counts=values["changed_at_each_token"]
            n=values["scenes"]
            if ((effect=="caption-last" and counts!=[0,0,0,n]) or (effect=="caption-spread" and counts!=[n]*4)
                    or (effect=="caption-salient" and (sum(counts)!=n or max(counts)==n))):
                raise ValueError("Teacher token placements did not vary as specified")
        row.update(layout=observed)
    return row


def pilot(sources,times):
    old=check(sources/"cycle-studio-fit-seed-pilot"/(COSMOS+"-1.json"),75131,"constant","scalar-2x",COSMOS,times,1)
    folder=sources/"cycle-caption-layout-pilot"
    rows={effect:check(folder/(effect+".json"),75131,effect,"scalar-2x",COSMOS,times,1) for effect in ("constant",*CAPTION_LAYOUTS)}
    if any(rows["constant"][k]!=old[k] for k in ("score","unit_score","raw","teacher","data","initial_state")):
        raise ValueError("Original fixed-position one-update fit did not reproduce")
    if any(v["data"]!=old["data"] or v["generator_parameters"]!=old["generator_parameters"] or
           v["critic_parameters"]!=old["critic_parameters"] for v in rows.values()) or len({v["teacher"] for v in rows.values()})!=len(rows):
        raise ValueError("Caption layout did not change the teacher on otherwise matched neutral scenes")
    return rows


def collect(root,sources,times):
    data={family:{} for family in FAMILIES}
    for seed in SEEDS:
        for family in FAMILIES:
            cells={}
            for effect in ("constant",*CAPTION_LAYOUTS):
                directory=(sources/"cycle-studio-fit-seed" if effect=="constant" else root)/family
                group={a:check(files(directory,seed,effect,a),seed,effect,a,family,times) for a in ARMS}
                matched(group)
                cells[effect]=group
            for a in ARMS:
                usable=[c[a] for c in cells.values() if "score" in c[a]]
                if len({v["data"] for v in usable})>1 or len({v["teacher"] for v in usable})!=len(usable):
                    raise ValueError("Different caption layouts require the same neutral scenes and distinct teacher fields")
            data[family][str(seed)]=cells
        for effect in ("constant",*CAPTION_LAYOUTS):
            for arm in ARMS:
                compare_inputs(data[COSMOS][str(seed)][effect][arm],data[UNET][str(seed)][effect][arm])
    return data


def summarize(data):
    report={}
    for family,rows in data.items():
        original={}
        for arm in ARMS:
            baseline=[r["constant"][arm].get("score") for r in rows.values()]
            original[arm]=None if None in baseline else fmean(baseline)
        arms={}
        for arm in ARMS:
            cells=[v[e][arm] for v in rows.values() for e in CAPTION_LAYOUTS]
            if any("score" not in v for v in cells):
                arms[arm]=dict(complete=False)
                continue
            seeds={s:fmean(r[e][arm]["score"] for e in CAPTION_LAYOUTS) for s,r in rows.items()}
            arms[arm]=dict(complete=True,mean=fmean(seeds.values()),nominal=fmean(v["unit_score"] for v in cells),seeds=seeds,
                           effects={e:fmean(r[e][arm]["score"] for r in rows.values()) for e in CAPTION_LAYOUTS})
        base=arms["baseline"]
        for arm in ARMS[1:]:
            val=arms[arm]
            if not base["complete"] or not val["complete"]:
                continue
            val["paired_wins"]=sum(v>base["seeds"][s] for s,v in val["seeds"].items())
            val["supported"]=(val["mean"]>base["mean"] and val["paired_wins"]>=4
                              and val["effects"]["caption-salient"]>base["effects"]["caption-salient"])
        report[family]=dict(original_fixed_slot=original,new_layouts=arms)
    return dict(families=report,supported=[a for a in ARMS[1:] if all(v["new_layouts"][a].get("supported") for v in report.values())])


def main(root,sources):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=dict(metric=PROTOCOL,seeds=list(SEEDS),fit_seed=FIT_SEED,arms=list(ARMS),new_effects=list(CAPTION_LAYOUTS),families=list(FAMILIES),
            teacher="The original three effects put the semantic vector into caption token zero. Keep identical neutral scenes, noise and vector length. Put the edit into the last token, the token with the strongest neutral feature 7, or distribute equal halves across all four tokens. All affect the whole image. Only the teacher reads this rule. Every candidate receives the same 16 teacher trajectories, 448 stock updates and separate calibration and held-out scenes. Verify the exposed and held-out shift tensors independently.",
            gate="Average the three new teacher layouts equally. A rate generalizes to this layout shift if it beats the shipped base in mean and on 4/5 frozen models in each architecture family, plus a positive mean advantage on the variable-token task in both families. Report all individual layouts and the original first-token reference without averaging that reference into the new score. This is transfer to new effects on the same model and neutral scene fixtures; it does not select a new Studio default.",
            source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"effect_trials.py",HERE/"toy.py",HERE/"studio_fit_seed.py",
                     HERE/"studio_trajectory_screen.py",HERE/"located_score.py")})
        if (root/"protocol.json").exists() and read(root/"protocol.json")!=spec:
            raise ValueError("Registered layout transfer changed")
        save(root/"protocol.json",spec)
        times=read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        save(root/"pilot.json",pilot(sources,times))
        def fit(family,seed,effect,arm,gpu):
            path=files(root/family,seed,effect,arm)
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists() and not path.with_suffix(".diverged.json").exists():
                cmd=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--backbone",family,"--seed",str(seed),"--fit-seed",str(FIT_SEED),
                     "--effect",effect,"--recipe","baseline" if arm=="baseline" else SCALAR_GAIN,"--steps","448","--training-scenes","16",
                     "--trajectory-schedule","studio10","--extended","--located","--output",str(path)]
                if arm!="baseline":
                    cmd+=["--generator-rate-factor","2" if arm=="scalar-2x" else "4"]
                with path.with_suffix(".log").open("a") as log:
                    launch_fit(cmd,gpu,dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),ANIMA_TOY_MAX_ACTIVE_FITS=str((3,7)[gpu])),log)
            check(path,seed,effect,arm,family,times)
        jobs=[]
        with ThreadPoolExecutor(3) as zero,ThreadPoolExecutor(7) as one:
            for i,seed in enumerate(SEEDS):
                for j,effect in enumerate(CAPTION_LAYOUTS):
                    for k,family in enumerate(FAMILIES):
                        for a,arm in enumerate(ARMS):
                            gpu=0 if (18*i+6*j+3*k+a)%10 in (0,3,6) else 1
                            jobs.append((zero,one)[gpu].submit(fit,family,seed,effect,arm,gpu))
            for job in jobs:
                job.result()
        while not (sources/"cycle-studio-fit-seed/decision.json").exists():
            time.sleep(20)
        data=collect(root,sources,times)
        save(root/"evidence.json",data)
        save(root/"decision.json",summarize(data))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("sources",type=Path)
    a=p.parse_args()
    main(a.root,a.sources)

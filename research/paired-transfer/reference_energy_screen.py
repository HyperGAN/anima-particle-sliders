"""Weight stock critic scores by the observed edit in the native teacher pair."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
import os
from pathlib import Path
from statistics import fmean
import sys
import time

from effect_trials import EFFECTS, SCALAR_GAIN, WEIGHTED_SCALARS
from located_score import PROTOCOL
from located_screen import digest
from portable_critic_screen import check_pair, receipt
from reachability_screen import HERE, PRODUCT, launch_fit, read, save
from studio_trajectory_screen import STAGES, checked_fit

UNIFORM = "scalar-2x"
ALIGNED, SHIFTED = WEIGHTED_SCALARS
ARMS = (UNIFORM, ALIGNED, SHIFTED)


def checked(path, seed, effect, arm, times, steps):
    if arm == UNIFORM:
        return checked_fit(path, seed, effect, arm, times, steps)
    row = receipt(path,seed,effect,arm,steps,generator_rate_factor=2)
    doc = read(path if "score" in row else path.with_suffix(".diverged.json"))
    if doc["trajectory_schedule"]!="studio10":
        raise ValueError("Unexpected trajectory")
    if "score" not in row:
        if doc["training_scenes"] != 16:
            raise ValueError("Diverged with an unexpected training set")
        return row
    g = doc["geometry"]
    if (doc["teacher_timesteps"] != times or doc["training_selection"]["exposed_rows"] != 320
            or g["pair_trial"] != arm or g["coordinate_mode"]!="edit-quadratic" or g["spatial_mask"] is not False
            or g["site_reduction"]!="half-uniform-half-reference-edit-energy" or g["reference_alignment"]!=WEIGHTED_SCALARS[arm]
            or not math.isclose(row["sigma"],g["training_edit_rms"])):
        raise ValueError("Unexpected generator or critic reduction")
    return dict(row,unit_score=doc["unit"]["score"],selected_dial=doc["selected"]["strength"])


def matched(rows):
    check_pair(rows)
    measured = [r for r in rows.values() if "score" in r]
    for r in measured[1:]:
        for key in ("model","teacher","inputs","sigma","data","generator_parameters","critic_parameters","initial_state"):
            if r[key] != measured[0][key]:
                raise ValueError("Unexpected difference before the scoring intervention: "+key)


def verify_pilot(sources, times):
    preflight = sources/"cycle-reference-energy-pilot"
    original = sources/"cycle-studio-tenstep-pilot/studio10-scalar-2x.json"
    ref,new = (checked_fit(p,75131,"constant",UNIFORM,times,1) for p in (original,preflight/("constant-"+SCALAR_GAIN+".json")))
    for key in ("score","unit_score","raw","teacher","inputs","initial_state","generator_parameters","critic_parameters"):
        if ref[key] != new[key]:
            raise ValueError("Uniform critic no longer reproduces its original one-update fit")
    pilots={a:checked(preflight/("quadrant-"+(SCALAR_GAIN if a==UNIFORM else a)+".json"),75131,"quadrant",a,times,1) for a in ARMS}
    matched(pilots)
    return dict(unchanged_uniform_raw=ref["raw"],paired_pilots=pilots)


def rows_for(out, source, stage, times):
    result={}
    for seed in STAGES[stage]:
        results={}
        for effect in EFFECTS:
            cell={}
            for arm in ARMS:
                p=(source if arm==UNIFORM else out)/stage/effect/arm/f"{seed}.json"
                cell[arm]=checked(p,seed,effect,arm,times,448)
            matched(cell)
            results[effect]=cell
        result[str(seed)]=results
    return result


def summarize(rows):
    totals={}
    for arm in ARMS:
        cells=[v[arm] for effects in rows.values() for v in effects.values()]
        if any("score" not in c for c in cells):
            totals[arm]=dict(complete=False)
            continue
        totals[arm]=dict(complete=True,mean=fmean(c["score"] for c in cells),nominal=fmean(c["unit_score"] for c in cells),
                         by_effect={e:fmean(v[e][arm]["score"] for v in rows.values()) for e in EFFECTS},
                         by_seed={s:fmean(v[arm]["score"] for v in effects.values()) for s,effects in rows.items()})
    return totals


def qualify(scores,wins):
    if any(not r["complete"] for r in scores.values()):
        return False
    a=scores[ALIGNED]
    b=scores[UNIFORM]
    delta={e:a["by_effect"][e]-b["by_effect"][e] for e in EFFECTS}
    return (a["mean"] >= b["mean"]+1 and delta["quadrant"]>=1 and min(delta["constant"],delta["context"])>=-1
            and a["mean"]>scores[SHIFTED]["mean"] and a["by_effect"]["quadrant"]>scores[SHIFTED]["by_effect"]["quadrant"]
            and sum(v>b["by_seed"][s] for s,v in a["by_seed"].items())>=wins)


def stage_fits(root,source,stage,times):
    def fit(seed,effect,arm,gpu):
        p=root/stage/effect/arm/f"{seed}.json"
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.is_file() and not p.with_suffix(".diverged.json").is_file():
            command=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--effect",effect,"--seed",str(seed),
                     "--recipe",arm,"--generator-rate-factor","2","--steps","448","--extended","--located",
                     "--training-scenes","16","--trajectory-schedule","studio10","--output",str(p)]
            with p.with_suffix(".log").open("a") as log:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), ANIMA_TOY_MAX_ACTIVE_FITS=str((3,7)[gpu]))
                launch_fit(command,gpu,env,log)
    futures=[]
    with ThreadPoolExecutor(2) as zero, ThreadPoolExecutor(6) as one:
        for i,seed in enumerate(STAGES[stage]):
            for j,effect in enumerate(EFFECTS):
                gpu=0 if (3*i+j)%4==0 else 1
                for arm in (ALIGNED,SHIFTED):
                    futures.append((zero,one)[gpu].submit(fit,seed,effect,arm,gpu))
        for future in futures:
            future.result()
    for s in STAGES[stage]:
        for e in EFFECTS:
            p=source/stage/e/UNIFORM/f"{s}.json"
            while not p.exists() and not p.with_suffix(".diverged.json").exists():
                time.sleep(15)
    rows=rows_for(root,source,stage,times)
    save(root/(stage+"-evidence.json"),rows)
    return summarize(rows)


def main(root,sources):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source=sources/"cycle-studio-tenstep"
        times=read(source/"pilot.json")["teacher_timesteps"]
        spec=dict(metric=PROTOCOL,arms=list(ARMS),stages={s:list(v) for s,v in STAGES.items()},
                  training="Same ten-step Turbo toy, 16 teacher pairs, 320 fields, 448 stock updates, 2× generator, same training-derived noise and normalized quadratic critic matrices.",
                  intervention="Within each example, average half the critic score uniformly and half in proportion to the squared clean target-minus-neutral field magnitude per site. For an all-zero edit use uniform weighting. The shifted control rolls the same weights halfway around the flattened field. No generator inputs or inference weights change. The reduction uses neither a segmentation label nor a site coordinate.",
                  gate="On development require at least +1 mean point and +1 local effect point over uniform, no broad or context loss exceeding one point, higher mean and localization score than shifted, and paired overall wins on at least two of three backbones. If eligible, repeat unchanged on the five confirmation backbones with four wins required. Report nominal strengths. A score of 95 defines a solved toy.",
                  source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"effect_trials.py",HERE/"studio_trajectory_screen.py",
                          PRODUCT/"lumen_studio/edit_coordinate_critic.py",PRODUCT/"lumen_studio_scoped/training.py")})
        path=root/"protocol.json"
        if path.exists() and read(path)!=spec:
            raise ValueError("Registered edit-energy study changed")
        save(path,spec)
        save(root/"pilot.json",verify_pilot(sources,times))
        dev=stage_fits(root,source,"development",times)
        eligible=qualify(dev,2)
        result=dict(development=dev,eligible=eligible,confirmed=False,solved=False)
        save(root/"screen.json",result)
        if eligible:
            confirmation=stage_fits(root,source,"confirmation",times)
            confirmed=qualify(confirmation,4)
            result.update(confirmation=confirmation,confirmed=confirmed,solved=confirmed and confirmation[ALIGNED]["mean"]>=95)
        save(root/"decision.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("sources",type=Path)
    args=parser.parse_args()
    main(args.root,args.sources)

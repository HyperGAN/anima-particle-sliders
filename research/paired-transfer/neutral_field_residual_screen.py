"""Test whether a small neutral-output residual generalizes beyond the operators it can express exactly."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
from statistics import fmean
import sys
import time

from safetensors import safe_open

from caption_layout_transfer import COSMOS, FIT_SEED, SEEDS, check, files
from effect_trials import EFFECTS, FIELD_EFFECTS, FIELD_RESIDUALS, SCALAR_GAIN
from field_teacher_transfer import ARMS as CONTROLS, checked as checked_field
from located_score import PROTOCOL
from located_screen import digest
from portable_critic_screen import check_pair, receipt
from reachability_screen import HERE, PRODUCT, launch_fit, read, save
from sixteen_teacher_screen import cache_index

LOCAL, POOLED = FIELD_RESIDUALS[:2]
TWO = "scalar-2x"
LEGACY = (*EFFECTS, "caption-salient")
TASKS = (*LEGACY, *FIELD_EFFECTS)
DEVELOPMENT = SEEDS[:3]


def fit(path, seed, effect, arm, gpu, steps, *, family=COSMOS):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() or path.with_suffix(".diverged.json").exists():
        return
    recipe = SCALAR_GAIN if arm == TWO else arm
    cmd = [sys.executable, "-u", str(HERE/"effect_trials.py"), "--backbone", family, "--seed", str(seed),
           "--fit-seed", str(FIT_SEED), "--effect", effect, "--recipe", recipe, "--steps", str(steps),
           "--training-scenes", "16", "--trajectory-schedule", "studio10", "--extended", "--located",
           "--generator-rate-factor", "2", "--output", str(path)]
    with path.with_suffix(".log").open("a") as log:
        launch_fit(cmd,gpu,dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),ANIMA_TOY_MAX_ACTIVE_FITS=str((3,7)[gpu])),log)


def initial_shapes(path, arm):
    scoped = read(path.with_suffix(".weights")/"raw.scoped.json")
    policies = scoped["initialization"]["parameter_policies"]
    unchanged, new = {}, {}
    for policy in policies:
        key = policy["name"]
        if key.startswith("adapter.neutral_field."):
            new[key] = policy
        else:
            unchanged[key] = policy["after_sha256"]
    expected = {"adapter.neutral_field.weight":[8,8],"adapter.neutral_field.bias":[8]} if arm in FIELD_RESIDUALS else {}
    if {k:v["shape"] for k,v in new.items()} != expected:
        raise ValueError("The residual layer added different parameters")
    return unchanged


def candidate(path, seed, effect, arm, times, steps, *, family=COSMOS):
    row = receipt(path,seed,effect,arm,steps,generator_rate_factor=2,fit_seed=FIT_SEED)
    if "score" not in row:
        diverged = read(path.with_suffix(".diverged.json"))
        if diverged["backbone"]!=family or diverged["training_scenes"]!=16:
            raise ValueError("Divergence belongs to a different fit")
        return row
    doc = read(path)
    idx = cache_index(path)
    geo = doc["geometry"]
    if (doc["teacher_timesteps"]!=times or doc["trajectory_schedule"]!="studio10" or doc["fit_seed"]!=1
            or doc["backbone"]!=family or idx["selection"]!=doc["training_selection"]
            or idx["selection"]["family_counts"]!=[4]*4 or len(idx["shards"])!=16 or any(s["count"]!=20 for s in idx["shards"])
            or geo["neutral_field"]!=arm or geo["spatial_mask"] or geo["field_gain"]!="one-learned-scalar"
            or not math.isclose(geo["training_edit_rms"],row["sigma"])):
        raise ValueError("Different critic, timestep schedule, exposure or neutral operator")
    with safe_open(path.with_suffix(".weights")/"raw.safetensors", framework="pt",device="cpu") as handle:
        metadata = json.loads(handle.metadata()["anima"])
        if metadata["format"]!="anima-toy-"+arm+"-v1" or metadata["architecture"]["field_blend"]!=arm:
            raise ValueError("The RAW uses a different architecture")
        A,b = (handle.get_tensor("neutral_field."+key) for key in ("weight","bias"))
        if tuple(A.shape)!=(8,8) or tuple(b.shape)!=(8,) or min(float(A.norm()),float(b.norm()))<=0:
            raise ValueError("The residual failed to learn both of its zero-initialized tensors")
    return dict(row,unit_score=doc["unit"]["score"],weight_norm=float(A.norm()),bias_norm=float(b.norm()))


def audit_group(rows, paths):
    check_pair(rows)
    valid = {a:r for a,r in rows.items() if "score" in r and (a==TWO or a in FIELD_RESIDUALS)}
    reference = valid.get(TWO)
    if not reference:
        return
    original = initial_shapes(paths[TWO],TWO)
    for arm,row in valid.items():
        if (initial_shapes(paths[arm],arm)!=original or row["critic_parameters"]!=reference["critic_parameters"]
               or row["initial_state"]["critic"]!=reference["initial_state"]["critic"] or row["initial_state"]["spatial_mask"]
               or row["sigma"]!=reference["sigma"]):
            raise ValueError("Starting weights outside the new layer, noise, or native critic differ")


def preflight(root, sources, times):
    paths = {arm:root/"pilot"/(arm+".json") for arm in (TWO,*FIELD_RESIDUALS)}
    seed,effect = 75131,"field-shear"
    control = checked_field(paths[TWO],seed,effect,TWO,COSMOS,times,2)
    prior = checked_field(sources/"cycle-off-caption-field-teachers/pilot"/COSMOS/(effect+".json"),
                          seed,effect,TWO,COSMOS,times,1)
    for key in ("teacher","inputs","initial_state","model","sigma"):
        if control[key] != prior[key]:
            raise ValueError("The original two-update control changed its start or train data")
    rows = {TWO:control, **{arm:candidate(paths[arm],seed,effect,arm,times,2) for arm in FIELD_RESIDUALS}}
    if any("score" not in r for r in rows.values()):
        raise ValueError("A native two-update preflight diverged")
    audit_group(rows,paths)
    return rows


def evidence(root,sources,times):
    rows={}
    for seed in DEVELOPMENT:
        rows[str(seed)]={}
        for effect in TASKS:
            origin = ("cycle-off-caption-field-teachers" if effect in FIELD_EFFECTS else
                      "cycle-caption-layout-transfer" if effect=="caption-salient" else "cycle-studio-fit-seed")
            paths = {arm:files(sources/origin/COSMOS,seed,effect,arm) for arm in CONTROLS}
            paths.update({arm:files(root/COSMOS,seed,effect,arm) for arm in FIELD_RESIDUALS})
            checked = checked_field if effect in FIELD_EFFECTS else check
            cell = {arm:checked(paths[arm],seed,effect,arm,COSMOS,times) for arm in CONTROLS}
            cell.update({arm:candidate(paths[arm],seed,effect,arm,times,448) for arm in FIELD_RESIDUALS})
            audit_group(cell,paths)
            rows[str(seed)][effect]=cell
    return rows


def summarize(rows):
    groups={"earlier tasks":LEGACY, "direct fields":FIELD_EFFECTS}
    arms=(*CONTROLS,*FIELD_RESIDUALS)
    if any("score" not in row for cells in rows.values() for cell in cells.values() for row in cell.values()):
        return dict(complete=False,advances=False)
    summary={}
    for arm in arms:
        by_task={e:fmean(c[e][arm]["score"] for c in rows.values()) for e in TASKS}
        by_group={g:{s:fmean(c[e][arm]["score"] for e in tasks) for s,c in rows.items()} for g,tasks in groups.items()}
        means={g:fmean(scores.values()) for g,scores in by_group.items()}
        nominal=fmean(c[e][arm]["unit_score"] for c in rows.values() for e in LEGACY)
        summary[arm]=dict(tasks=by_task,seeds=by_group,means=means,nominal_earlier=nominal)
    local,fixed,pooled=(summary[a] for a in (LOCAL,TWO,POOLED))
    legacy="earlier tasks"
    gate=dict(earlier_difference=local["means"][legacy]-fixed["means"][legacy],
        earlier_wins=sum(local["seeds"][legacy][s]>fixed["seeds"][legacy][s] for s in rows),
        nominal_difference=local["nominal_earlier"]-fixed["nominal_earlier"],
        field_difference=local["means"]["direct fields"]-fixed["means"]["direct fields"],
        shear_vs_pooled=local["tasks"]["field-shear"]-pooled["tasks"]["field-shear"],
        shear_wins=sum(c["field-shear"][LOCAL]["score"]>c["field-shear"][POOLED]["score"] for c in rows.values()))
    advances=(gate["earlier_difference"]>=1 and gate["earlier_wins"]>=2 and gate["nominal_difference"]>=-1 and
              gate["field_difference"]>=5 and gate["shear_vs_pooled"]>=2 and gate["shear_wins"]>=2)
    return dict(complete=True,scores=summary,gate=gate,advances=advances)


def main(root,sources):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=dict(metric=PROTOCOL,seeds=list(DEVELOPMENT),fit_seed=FIT_SEED,backbone=COSMOS,
            earlier=list(LEGACY),direct=list(FIELD_EFFECTS),controls=list(CONTROLS),new=list(FIELD_RESIDUALS),
            design="Add one zero-initialized, shared affine map on the neutral velocity channels to the 2× grid-free caption generator. Scale its residual by the dial. The pooled control has the same 72 parameters and averages the neutral velocity over spatial and temporal dimensions before applying the map. The critic, noise rule, optimizer settings and 16 native teachers remain matched.",
            rule="For the position-wise affine arm to advance, require at least one calibrated point and two of three model wins over fixed 2× on four already existing tasks, losing at most one point at nominal strength. Also require at least five points over 2× on the two direct-field tasks and two points over the pooled control on field shear with two of three paired wins. The direct teachers lie inside this architecture by construction so gains there alone do not justify advancing.",
            source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"effect_trials.py",HERE/"field_teacher_transfer.py",
                PRODUCT/"lumen_studio/shared_displacement.py",PRODUCT/"lumen_studio/particles.py",PRODUCT/"lumen_studio_scoped/training.py")})
        if (root/"protocol.json").exists() and read(root/"protocol.json")!=protocol:
            raise ValueError("Registered screening criteria changed")
        save(root/"protocol.json",protocol)
        times=read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        with ThreadPoolExecutor(3) as pool:
            jobs=[pool.submit(fit,root/"pilot"/(arm+".json"),75131,"field-shear",arm,gpu,2)
                  for arm,gpu in zip((TWO,*FIELD_RESIDUALS),(0,1,1),strict=True)]
            for job in jobs:
                job.result()
        save(root/"pilot.json",preflight(root,sources,times))
        queue=Queue()
        for seed in DEVELOPMENT:
            for effect in TASKS:
                for arm in FIELD_RESIDUALS:
                    queue.put((seed,effect,arm))
        def worker(gpu):
            while True:
                try:
                    seed,effect,arm=queue.get_nowait()
                except Empty:
                    return
                path=files(root/COSMOS,seed,effect,arm)
                fit(path,seed,effect,arm,gpu,448)
                candidate(path,seed,effect,arm,times,448)
        with ThreadPoolExecutor(10) as pool:
            jobs=[pool.submit(worker,gpu) for gpu in (0,1,1,0,1,1,0,1,1,1)]
            for job in jobs:
                job.result()
        while not (sources/"cycle-off-caption-field-teachers/decision.json").exists():
            time.sleep(20)
        rows=evidence(root,sources,times)
        save(root/"evidence.json",rows)
        save(root/"decision.json",summarize(rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("sources",type=Path)
    args=parser.parse_args()
    main(args.root,args.sources)

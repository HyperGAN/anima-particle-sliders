"""Test one extra neutral-conditioned caption direction without allocating a spatial gain map."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
from statistics import fmean
import sys

from safetensors import safe_open

from effect_trials import SCALAR_GAIN, TWO_DIRECTIONS
from generator_rate_screen import DEV, EFFECTS
from located_score import PROTOCOL
from located_screen import digest
from portable_critic_screen import check_pair, receipt
from reachability_screen import HERE, PRODUCT, launch_fit, read, save
from studio_trajectory_screen import checked_fit
from toy import COSMOS

OWN,DONOR = TWO_DIRECTIONS
TWO,FOUR = "scalar-2x","scalar-4x"
ARMS = (TWO,FOUR,OWN,DONOR)
FRESH = (481121,482281,483367,484413,485543)


def checked(path,seed,effect,arm,times,steps=448):
    if arm in (TWO,FOUR):
        return checked_fit(path,seed,effect,arm,times,steps)
    row = receipt(path,seed,effect,arm,steps,generator_rate_factor=2)
    doc = read(path if "score" in row else path.with_suffix(".diverged.json"))
    if doc["trajectory_schedule"]!="studio10" or doc["backbone"]!=COSMOS:
        raise ValueError("Unexpected trajectory or frozen family")
    if "score" not in row:
        if doc["training_scenes"]!=16:
            raise ValueError("Wrong training exposure on a diverged fit")
        return row
    geo = doc["geometry"]
    selection = doc["training_selection"]
    if (doc["teacher_timesteps"]!=times or (selection["exposed_scenes"],selection["exposed_rows"],selection["family_counts"])!=(16,320,[4]*4)
            or row["model"]!=dict(model=COSMOS,seed=seed,protocol="multi-effect-v1",trajectory_schedule="studio10")
            or geo["pair_trial"]!=arm or geo["caption_directions"]!=2 or geo["second_direction_condition"]!=TWO_DIRECTIONS[arm]
            or geo["field_gain"]!="one-learned-scalar" or geo["spatial_mask"] is not False or geo["coordinate_mode"]!="edit-quadratic"
            or not geo["spectral_norm"] or not math.isclose(row["sigma"],geo["training_edit_rms"])):
        raise ValueError("Wrong generator, conditioning, noise or native schedule")
    with safe_open(str(path.with_suffix(".weights")/"raw.safetensors"),framework="pt",device="cpu") as sf:
        meta = json.loads(sf.metadata()["anima"])
        direction = sf.get_tensor("field_blend.extra_direction")
        key = sf.get_tensor("field_blend.key")
        if (meta["format"]!="anima-toy-"+arm+"-v1" or meta["architecture"]["field_blend"]!=arm
                or tuple(direction.shape)!=(4,16) or tuple(key.shape)!=(64,) or any(k.startswith("field_blend.mask.") for k in sf.keys())
                or list(sf.get_slice("field_blend.donors").get_shape()) != ([64,4,16] if arm==DONOR else [0,4,16])):
            raise ValueError("Unexpected exported caption direction or conditioner")
        magnitude = float(direction.float().norm())
    return dict(row,unit_score=doc["unit"]["score"],selected_dial=doc["selected"]["strength"],extra_direction_norm=magnitude)


def matched(rows):
    check_pair(rows)
    usable = [v for v in rows.values() if "score" in v]
    if not usable:
        return
    base = usable[0]
    common = base["initial_state"].get("common_generator",base["initial_state"]["generator"])
    for row in usable:
        init = row["initial_state"]
        if (init.get("common_generator",init["generator"])!=common or init["critic"]!=base["initial_state"]["critic"]
                or row["critic_parameters"]!=base["critic_parameters"] or row["sigma"]!=base["sigma"] or init["spatial_mask"]):
            raise ValueError("The control and extra-direction fits started from different common parameters")
    if OWN in rows and DONOR in rows and all("score" in rows[a] for a in (OWN,DONOR)):
        if rows[OWN]["generator_parameters"]!=rows[DONOR]["generator_parameters"]:
            raise ValueError("The donor control has different learned parameters at initialization")


def pilot(sources,times):
    folder=sources/"cycle-two-caption-directions-pilot"
    primary=checked(sources/"cycle-studio-tenstep-pilot/studio10-scalar-2x.json",75131,"constant",TWO,times,1)
    rows={a:checked(folder/((SCALAR_GAIN if a==TWO else a)+".json"),75131,"constant",a,times,1) for a in (TWO,OWN,DONOR)}
    matched(rows)
    if any(primary[k]!=rows[TWO][k] for k in ("raw","score","unit_score","initial_state","teacher","inputs")):
        raise ValueError("Original one-update fit no longer replays")
    if any(rows[a]["extra_direction_norm"]<=0 for a in (OWN,DONOR)):
        raise ValueError("Native generator optimizer did not update the added direction")
    return rows


def evidence(root,sources,stage,times):
    rows={}
    for seed in DEV if stage=="development" else FRESH:
        rows[str(seed)]={}
        for effect in EFFECTS:
            cells={}
            for arm in ARMS:
                folder=sources/"cycle-studio-tenstep" if stage=="development" and arm in (TWO,FOUR) else root
                path=folder/stage/effect/arm/f"{seed}.json"
                cells[arm]=checked(path,seed,effect,arm,times)
            matched(cells)
            rows[str(seed)][effect]=cells
    return rows


def report(rows):
    if any("score" not in entry for by_eff in rows.values() for cells in by_eff.values() for entry in cells.values()):
        return dict(complete=False,passes=False)
    scores={}
    for arm in ARMS:
        seeds={s:fmean(v[arm]["score"] for v in cells.values()) for s,cells in rows.items()}
        effects={e:fmean(c[e][arm]["score"] for c in rows.values()) for e in EFFECTS}
        unit=fmean(v[arm]["unit_score"] for cells in rows.values() for v in cells.values())
        scores[arm]=dict(mean=fmean(seeds.values()),nominal=unit,seeds=seeds,effects=effects)
    own=scores[OWN]
    wins={a:sum(v>scores[a]["seeds"][s] for s,v in own["seeds"].items()) for a in (TWO,FOUR,DONOR)}
    required=2 if len(rows)==3 else 4
    passes=(all(own["mean"]>=scores[a]["mean"]+margin and wins[a]>=required for a,margin in ((TWO,1.),(FOUR,1.),(DONOR,.5)))
            and own["nominal"]>=scores[TWO]["nominal"]-1 and all(own["effects"][e]>=scores[TWO]["effects"][e]-2 for e in EFFECTS))
    return dict(complete=True,scores=scores,wins=wins,passes=passes)


def run_stage(root,sources,stage,times):
    seeds,arms=(DEV,(OWN,DONOR)) if stage=="development" else (FRESH,ARMS)
    def fit(seed,effect,arm,gpu):
        p=root/stage/effect/arm/f"{seed}.json"
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists() and not p.with_suffix(".diverged.json").exists():
            cmd=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--seed",str(seed),"--effect",effect,"--recipe",
                 SCALAR_GAIN if arm in (TWO,FOUR) else arm,"--steps","448","--training-scenes","16","--trajectory-schedule","studio10",
                 "--generator-rate-factor","4" if arm==FOUR else "2","--extended","--located","--output",str(p)]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),ANIMA_TOY_MAX_ACTIVE_FITS=str((3,7)[gpu]))
            with p.with_suffix(".log").open("a") as log:
                launch_fit(cmd,gpu,env,log)
        checked(p,seed,effect,arm,times)
    with ThreadPoolExecutor(3) as zero,ThreadPoolExecutor(7) as one:
        jobs=[]
        for i,seed in enumerate(seeds):
            for j,effect in enumerate(EFFECTS):
                gpu=0 if (i*3+j)%4==0 else 1
                jobs.extend((zero,one)[gpu].submit(fit,seed,effect,a,gpu) for a in arms)
        for job in jobs:
            job.result()
    rows=evidence(root,sources,stage,times)
    save(root/(stage+"-evidence.json"),rows)
    return report(rows)


def main(root,sources):
    root.mkdir(exist_ok=True,parents=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        proto=dict(metric=PROTOCOL,arms=list(ARMS),seeds=dict(development=list(DEV),confirmation=list(FRESH)),effects=list(EFFECTS),
                   method="Add one zero-initialized 4-by-16 shared caption direction and a 64-value normalized key to the grid-free 2x generator. A bounded signed projection of the neutral caption mixes the additional direction before the original caption gate. The donor control uses the same learned tensors and score reduction but selects an independent neutral-only donor for the extra mixture weight. The original generator gate always uses the actual neutral caption. Both generators use a single scalar field gain and the same two frozen network calls.",
                   rule="Require at least +1 overall calibrated point versus each of the two fixed rates and +0.5 versus the matched donor. Require paired wins versus all three on 2/3 development and then 4/5 previously unused backbones. Nominal score must be within one point of the original 2x or better, with no effect losing more than two points. Only advance a qualifying development arm to the independent confirmation. These exploratory fits do not change the registered Studio trial.",
                   source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"effect_trials.py",HERE/"portable_critic_screen.py",
                           PRODUCT/"lumen_studio/particles.py",PRODUCT/"lumen_studio/shared_displacement.py",PRODUCT/"lumen_studio_scoped/training.py")})
        if (root/"protocol.json").exists() and read(root/"protocol.json")!=proto:
            raise ValueError("Registered two-direction trial changed")
        save(root/"protocol.json",proto)
        times=read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        save(root/"pilot.json",pilot(sources,times))
        dev=run_stage(root,sources,"development",times)
        save(root/"screen.json",dev)
        confirm=run_stage(root,sources,"confirmation",times) if dev["passes"] else None
        save(root/"decision.json",dict(development=dev,confirmation=confirm,qualified=bool(confirm and confirm["passes"])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("sources",type=Path)
    a=p.parse_args()
    main(a.root,a.sources)

"""Test the relative scale of routed and direct components in the grid-free caption edit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
import os
from pathlib import Path
from statistics import fmean
import sys

import json
from safetensors import safe_open
from safetensors.torch import load_file
import torch

from effect_trials import CAPTION_PATHS, SCALAR_GAIN
from generator_rate_screen import DEV, EFFECTS
from located_score import PROTOCOL
from located_screen import digest
from lumen_studio.comparison import WinnerBranch
from portable_critic_screen import check_pair, receipt
from reachability_screen import HERE, PRODUCT, launch_fit, read, save
from sixteen_teacher_screen import cache_index
from studio_trajectory_screen import checked_fit
from toy import COSMOS, UNET

TWO, FOUR = "scalar-2x","scalar-4x"
LOW, HIGH = CAPTION_PATHS
ARMS = (TWO,FOUR,LOW,HIGH)
FRESH = (511109,512219,513337,514423,515527)


@torch.no_grad()
def components(raw):
    state=load_file(raw,device="cpu")
    with safe_open(raw,framework="pt") as f:
        alpha=json.loads(f.metadata()["anima"])["architecture"]["alpha"]
    branch=WinnerBranch(64,64,alpha=alpha)
    branch.load_state_dict({k.removeprefix("branches.0."):v for k,v in state.items() if k.startswith("branches.0.")})
    direct=state["field_blend.displacement"].flatten()
    routed=branch(state["field_blend.query"],state["particles"]).flatten()
    result=dict(alpha=alpha,direct_norm=float(direct.norm()),routed_norm=float(routed.norm()),sum_norm=float((direct+routed).norm()),
                up_nonzero=int(torch.count_nonzero(branch.up.weight)),direct_nonzero=int(torch.count_nonzero(direct)))
    if result["direct_norm"] and result["routed_norm"]:
        result["cosine"]=float(torch.nn.functional.cosine_similarity(direct,routed,dim=0))
    return result


def checked(path,seed,effect,arm,family,times,steps=448):
    if arm in (TWO,FOUR):
        row=checked_fit(path,seed,effect,arm,times,steps,backbone=family)
    else:
        row=receipt(path,seed,effect,arm,steps,generator_rate_factor=2)
        doc=read(path if "score" in row else path.with_suffix(".diverged.json"))
        if doc["backbone"]!=family or doc["trajectory_schedule"]!="studio10":
            raise ValueError("Wrong frozen model or trajectory")
        if "score" not in row:
            if doc["training_scenes"]!=16:
                raise ValueError("Diverged fit had different exposure")
            return row
        geo=doc["geometry"]
        idx=cache_index(path)
        sel=doc["training_selection"]
        if (doc["teacher_timesteps"]!=times or len(idx["shards"])!=16 or any(s["count"]!=20 for s in idx["shards"])
                or sel!=idx["selection"] or (sel["exposed_scenes"],sel["exposed_rows"],sel["family_counts"])!=(16,320,[4]*4)
                or row["model"]!=dict(model=family,seed=seed,protocol="multi-effect-v1",trajectory_schedule="studio10")
                or geo["pair_trial"]!=arm or geo["routed_branch_alpha"]!=CAPTION_PATHS[arm] or geo["spatial_mask"] is not False
                or geo["field_gain"]!="one-learned-scalar" or not geo["spectral_norm"] or not math.isclose(geo["training_edit_rms"],row["sigma"])):
            raise ValueError("Unexpected generator path, native exposure or critic")
        row.update(unit_score=doc["unit"]["score"],selected_dial=doc["selected"]["strength"])
    if "score" in row:
        parts=components(path.with_suffix(".weights")/"raw.safetensors")
        if parts["alpha"]!=CAPTION_PATHS.get(arm,8) or min(parts["routed_norm"],parts["direct_norm"])<=0:
            raise ValueError("Wrong routed scale or inactive displacement component in the trained RAW")
        row["components"]=parts
    return row


def matched(cells):
    check_pair(cells)
    complete=[v for v in cells.values() if "score" in v]
    for row in complete[1:]:
        if any(complete[0][k]!=row[k] for k in ("sigma","data","teacher","inputs","model","generator_parameters","critic_parameters","initial_state")):
            raise ValueError("Initial generator, discriminator or data differs")


def pilot(sources,times):
    folder=sources/"cycle-caption-route-alpha-pilot"
    control=checked(sources/"cycle-studio-tenstep-pilot/studio10-scalar-2x.json",75131,"constant",TWO,COSMOS,times,1)
    cells={a:checked(folder/((SCALAR_GAIN if a==TWO else a)+".json"),75131,"constant",a,COSMOS,times,1) for a in (TWO,LOW,HIGH)}
    matched(cells)
    if any(cells[TWO][k]!=control[k] for k in ("raw","score","unit_score","initial_state","components","teacher","inputs")):
        raise ValueError("Original one-step fit did not reproduce")
    return cells


def evidence(root,sources,stage,family,times,arms):
    rows={}
    for seed in DEV if stage=="development" else FRESH:
        cells={}
        for e in EFFECTS:
            entries={}
            for arm in arms:
                folder=sources/"cycle-studio-tenstep"/stage if stage=="development" and arm in (TWO,FOUR) else root/stage/family
                entries[arm]=checked(folder/e/arm/f"{seed}.json",seed,e,arm,family,times)
            matched(entries)
            cells[e]=entries
        rows[str(seed)]=cells
    return rows


def scores(rows,arms):
    result={}
    for arm in arms:
        cells=[v[arm] for effects in rows.values() for v in effects.values()]
        if any("score" not in v for v in cells):
            result[arm]=dict(complete=False)
            continue
        result[arm]=dict(complete=True,mean=fmean(v["score"] for v in cells),nominal=fmean(v["unit_score"] for v in cells),
            effects={e:fmean(v[e][arm]["score"] for v in rows.values()) for e in EFFECTS},
            seeds={s:fmean(c[arm]["score"] for c in effects.values()) for s,effects in rows.items()})
    return result


def qualifies(values,arm,wins):
    if not all(values[k]["complete"] for k in (TWO,FOUR,arm)):
        return False
    candidate=values[arm]
    return (all(candidate["mean"]>=values[k]["mean"]+1 and sum(v>values[k]["seeds"][s] for s,v in candidate["seeds"].items())>=wins
                for k in (TWO,FOUR)) and candidate["nominal"]>=values[TWO]["nominal"]-1
            and all(candidate["effects"][e]>=values[TWO]["effects"][e]-2 for e in EFFECTS))


def run_stage(root,sources,stage,family,times,arms):
    seeds=DEV if stage=="development" else FRESH
    fresh=[a for a in arms if stage!="development" or a not in (TWO,FOUR)]
    def fit(seed,effect,arm,gpu):
        p=root/stage/family/effect/arm/f"{seed}.json"
        p.parent.mkdir(exist_ok=True,parents=True)
        if not p.exists() and not p.with_suffix(".diverged.json").exists():
            cmd=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--seed",str(seed),"--effect",effect,"--backbone",family,
                 "--recipe",SCALAR_GAIN if arm in (TWO,FOUR) else arm,"--steps","448","--trajectory-schedule","studio10",
                 "--generator-rate-factor","4" if arm==FOUR else "2","--training-scenes","16","--extended","--located","--output",str(p)]
            with p.with_suffix(".log").open("a") as log:
                launch_fit(cmd,gpu,dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),ANIMA_TOY_MAX_ACTIVE_FITS=str((3,7)[gpu])),log)
        checked(p,seed,effect,arm,family,times)
    futures=[]
    with ThreadPoolExecutor(3) as zero,ThreadPoolExecutor(7) as one:
        for i,seed in enumerate(seeds):
            for j,effect in enumerate(EFFECTS):
                gpu=0 if (i*3+j)%4==0 else 1
                futures.extend((zero,one)[gpu].submit(fit,seed,effect,a,gpu) for a in fresh)
        for f in futures:
            f.result()
    rows=evidence(root,sources,stage,family,times,arms)
    save(root/(stage+"-"+family+"-evidence.json"),rows)
    return scores(rows,arms)


def main(root,sources):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=dict(metric=PROTOCOL,arms=list(ARMS),seeds=dict(development=list(DEV),confirmation=list(FRESH)),
            effects=list(EFFECTS),method="The trained caption displacement is a sum of a direct tensor and a particle branch on a constant query. Set the routed branch alpha to 2 or 32, one quarter or four times its original 8, at the previously qualified 2x generator learning rate. Both displacement terms remain trainable. Keep the caption gate, field amplitude, original initialized tensors, discriminator, 16 teacher pairs and 448 stock updates matched. Verify the actual alpha and both nonzero displacement components in every RAW. A direct-only pilot disconnected the required particle bank and did not complete a single update.",
            rule="Advance the highest development arm exceeding both original fixed rates by one overall point and on 2/3 backbones, with nominal score within one point of original 2x and no effect losing over two points. Exact ties favor the lower routed scale. Repeat on five previously unused Cosmos backbones and five conditional U-Nets, requiring 4/5 paired wins and the same margins in each family. No candidate enters the registered real trial.",
            source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"effect_trials.py",HERE/"portable_critic_screen.py",
                      PRODUCT/"lumen_studio/particles.py",PRODUCT/"lumen_studio/shared_displacement.py",PRODUCT/"lumen_studio_scoped/training.py")})
        if (root/"protocol.json").exists() and read(root/"protocol.json")!=protocol:
            raise ValueError("Registered branch scale study changed")
        save(root/"protocol.json",protocol)
        times=read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        save(root/"pilot.json",pilot(sources,times))
        dev=run_stage(root,sources,"development",COSMOS,times,ARMS)
        eligible=[a for a in (LOW,HIGH) if qualifies(dev,a,2)]
        selected=max(eligible,key=lambda a:dev[a]["mean"],default=None)
        save(root/"screen.json",dict(development=dev,selected=selected))
        confirm={f:run_stage(root,sources,"confirmation",f,times,(TWO,FOUR,selected)) for f in (COSMOS,UNET)} if selected else {}
        save(root/"decision.json",dict(development=dev,selected=selected,confirmation=confirm,
             qualified=bool(confirm) and all(qualifies(v,selected,4) for v in confirm.values())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("sources",type=Path)
    a=p.parse_args()
    main(a.root,a.sources)

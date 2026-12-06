"""Train a content-dependent caption-token gain and compare against an independent-caption control."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
from statistics import fmean
import sys
import time

from safetensors import safe_open

from caption_layout_transfer import CAPTION_LAYOUTS, check as archived, expected_layout
from effect_trials import EFFECTS, SCALAR_GAIN, TOKEN_WEIGHTS
from located_score import PROTOCOL
from located_screen import digest
from portable_critic_screen import check_pair, receipt
from reachability_screen import HERE, PRODUCT, launch_fit, read, save
from sixteen_teacher_screen import cache_index
from studio_fit_seed import COSMOS, UNET, FIT_SEED, SEEDS, files

OWN,DONOR=TOKEN_WEIGHTS
TWO,FOUR="scalar-2x","scalar-4x"
ARMS=(TWO,FOUR,OWN,DONOR)
TASKS=(*EFFECTS,*CAPTION_LAYOUTS)
DEV=SEEDS[:3]
FRESH=(521107,522223,523337,524417,525547)


def checked(path,seed,effect,arm,family,times,steps=448):
    if arm in (TWO,FOUR):
        return archived(path,seed,effect,arm,family,times,steps)
    row=receipt(path,seed,effect,arm,steps,generator_rate_factor=2,fit_seed=FIT_SEED)
    doc=read(path if "score" in row else path.with_suffix(".diverged.json"))
    if doc["backbone"]!=family or doc["trajectory_schedule"]!="studio10" or doc["fit_seed"]!=FIT_SEED:
        raise ValueError("Wrong model, trajectory or fit seed")
    if "score" not in row:
        if doc["training_scenes"]!=16:
            raise ValueError("Different exposure in a diverged run")
        return row
    idx=cache_index(path)
    sel=doc["training_selection"]
    geo=doc["geometry"]
    if (doc["teacher_timesteps"]!=times or sel!=idx["selection"] or len(idx["shards"])!=16 or any(s["count"]!=20 for s in idx["shards"])
            or (sel["exposed_scenes"],sel["exposed_rows"],sel["family_counts"])!=(16,320,[4]*4)
            or row["model"]!=dict(model=family,seed=seed,protocol="multi-effect-v1",trajectory_schedule="studio10")
            or geo["token_gain"]!="mean-one-softmax" or geo["token_gain_condition"]!=TOKEN_WEIGHTS[arm] or geo["pair_trial"]!=arm
            or geo["coordinate_mode"]!="edit-quadratic" or geo["spatial_mask"] is not False or not geo["spectral_norm"]
            or geo["field_gain"]!="one-learned-scalar" or not math.isclose(geo["training_edit_rms"],row["sigma"])):
        raise ValueError("Wrong conditioner, training exposure, generator or critic")
    if effect in CAPTION_LAYOUTS:
        row["layout"]=doc["teacher_caption_layout"]
        if row["layout"]!=expected_layout(seed,effect):
            raise ValueError("Different teacher token layout")
    with safe_open(path.with_suffix(".weights")/"raw.safetensors",framework="pt",device="cpu") as sf:
        m=json.loads(sf.metadata()["anima"])
        key=sf.get_tensor("field_blend.key")
        if (m["format"]!="anima-toy-"+arm+"-v1" or m["architecture"]["field_blend"]!=arm or tuple(key.shape)!=(16,)
                or sf.get_slice("field_blend.donors").get_shape()!=([64,4,16] if arm==DONOR else [0,4,16])
                or any(k.startswith("field_blend.mask.") for k in sf.keys())):
            raise ValueError("Serialized slider does not contain the registered token scorer")
    return dict(row,unit_score=doc["unit"]["score"],selected_dial=doc["selected"]["strength"],key_norm=float(key.norm()))


def matched(rows):
    check_pair(rows)
    usable=[r for r in rows.values() if "score" in r]
    if not usable:
        return
    first=usable[0]
    ini=first["initial_state"]
    for r in usable:
        other=r["initial_state"]
        if (r["sigma"]!=first["sigma"] or r["critic_parameters"]!=first["critic_parameters"] or ini["critic"]!=other["critic"]
                or ini.get("common_generator",ini["generator"])!=other.get("common_generator",other["generator"])
                or other["spatial_mask"] or r.get("layout")!=first.get("layout")):
            raise ValueError("Unmatched starting weights, conditioning, teachers or noise")
    if all(a in rows and "score" in rows[a] for a in (OWN,DONOR)) and rows[OWN]["generator_parameters"]!=rows[DONOR]["generator_parameters"]:
        raise ValueError("Own-caption and donor token scorers had different learned parameters at initialization")


def pilot(sources,times):
    folder=sources/"cycle-content-token-gain-pilot"
    rows={a:checked(folder/((SCALAR_GAIN if a==TWO else a)+".json"),75131,"caption-salient",a,COSMOS,times,2) for a in (TWO,OWN,DONOR)}
    matched(rows)
    if min(rows[a]["key_norm"] for a in (OWN,DONOR))<=0:
        raise ValueError("The token weights did not receive an update")
    prev=archived(sources/"cycle-caption-layout-pilot/caption-salient.json",75131,"caption-salient",TWO,COSMOS,times,1)
    if any(prev[k]!=rows[TWO][k] for k in ("initial_state","teacher","inputs","sigma","model","layout")):
        raise ValueError("Two-update pilot differs from the original one-update starting point")
    return rows


def evidence(root,sources,stage,family,times):
    all_rows={}
    for seed in DEV if stage=="development" else FRESH:
        rows={}
        for effect in TASKS:
            cells={}
            for arm in ARMS:
                if stage=="development" and arm in (TWO,FOUR):
                    src="cycle-caption-layout-transfer" if effect in CAPTION_LAYOUTS else "cycle-studio-fit-seed"
                    p=files(sources/src/family,seed,effect,arm)
                else:
                    p=root/stage/family/effect/arm/f"{seed}.json"
                cells[arm]=checked(p,seed,effect,arm,family,times)
            matched(cells)
            rows[effect]=cells
        all_rows[str(seed)]=rows
    return all_rows


def report(rows):
    if any("score" not in v for c in rows.values() for group in c.values() for v in group.values()):
        return dict(complete=False,passes=False)
    s={}
    for arm in ARMS:
        effects={e:fmean(c[e][arm]["score"] for c in rows.values()) for e in TASKS}
        seeds={k:fmean(c[e][arm]["score"] for e in CAPTION_LAYOUTS) for k,c in rows.items()}
        s[arm]=dict(new_mean=fmean(seeds.values()),original_mean=fmean(effects[e] for e in EFFECTS),
                    new_nominal=fmean(c[e][arm]["unit_score"] for c in rows.values() for e in CAPTION_LAYOUTS),
                    new_by_seed=seeds,effects=effects)
    a=s[OWN]
    wins={c:sum(v>s[c]["new_by_seed"][k] for k,v in a["new_by_seed"].items()) for c in (TWO,FOUR,DONOR)}
    required=2 if len(rows)==3 else 4
    passes=(all(a["new_mean"]>=s[c]["new_mean"]+delta and wins[c]>=required for c,delta in ((TWO,1.),(FOUR,1.),(DONOR,.5)))
            and a["effects"]["caption-salient"]>=s[TWO]["effects"]["caption-salient"]+2
            and a["effects"]["caption-salient"]>=s[DONOR]["effects"]["caption-salient"]+1
            and a["original_mean"]>=s[TWO]["original_mean"]-1 and all(a["effects"][e]>=s[TWO]["effects"][e]-2 for e in EFFECTS))
    return dict(complete=True,passes=passes,scores=s,paired_wins=wins)


def run_stage(root,sources,stage,family,times):
    seeds,arms=(DEV,(OWN,DONOR)) if stage=="development" else (FRESH,ARMS)
    def fit(seed,effect,arm,gpu):
        path=root/stage/family/effect/arm/f"{seed}.json"
        path.parent.mkdir(exist_ok=True,parents=True)
        if not path.exists() and not path.with_suffix(".diverged.json").exists():
            cmd=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--backbone",family,"--seed",str(seed),"--fit-seed",str(FIT_SEED),
                 "--effect",effect,"--recipe",SCALAR_GAIN if arm in (TWO,FOUR) else arm,"--generator-rate-factor","4" if arm==FOUR else "2",
                 "--steps","448","--training-scenes","16","--trajectory-schedule","studio10","--extended","--located","--output",str(path)]
            with path.with_suffix(".log").open("a") as log:
                launch_fit(cmd,gpu,dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),ANIMA_TOY_MAX_ACTIVE_FITS=str((3,7)[gpu])),log)
        checked(path,seed,effect,arm,family,times)
    jobs=[]
    with ThreadPoolExecutor(3) as zero,ThreadPoolExecutor(7) as one:
        for i,seed in enumerate(seeds):
            for j,effect in enumerate(TASKS):
                for k,arm in enumerate(arms):
                    gpu=0 if (len(arms)*(len(TASKS)*i+j)+k)%10 in (0,3,6) else 1
                    jobs.append((zero,one)[gpu].submit(fit,seed,effect,arm,gpu))
        for job in jobs:
            job.result()
    if stage=="development":
        for seed in seeds:
            for effect in TASKS:
                src="cycle-caption-layout-transfer" if effect in CAPTION_LAYOUTS else "cycle-studio-fit-seed"
                for arm in (TWO,FOUR):
                    path=files(sources/src/family,seed,effect,arm)
                    while not path.exists() and not path.with_suffix(".diverged.json").exists():
                        time.sleep(20)
    data=evidence(root,sources,stage,family,times)
    save(root/(stage+"-"+family+"-evidence.json"),data)
    return report(data)


def main(root,sources):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=dict(metric=PROTOCOL,arms=list(ARMS),effects=list(TASKS),seeds=dict(development=list(DEV),confirmation=list(FRESH)),fit_seed=FIT_SEED,
            intervention="A new shared 16-value key scores each neutral caption token. Multiplying the shared caption displacement by mean-one softmax weights lets the actual token content modulate the edit. The controls use the same key and conditioning calculation with an unrelated fixed neutral caption, or the original fixed 2x/4x generator. The original scene gate always reads the correct caption. No spatial input, image mask, token labels or additional model forwards enter the generator.",
            gate="Advance only the own-caption scorer. On the three new layouts require +1 mean against the two original rates, +0.5 against the donor, and 2/3 paired wins against all controls. On the variable token require +2 against original 2x and +1 against donor. On the original three effects require the mean within one point of 2x and no effect down by over two points. If eligible, require the same margins and 4/5 wins on five previously unused backbones in each of Cosmos and U-Net. The first complete new-layout Cosmos model was visible when this hypothesis was registered.",
            source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"effect_trials.py",HERE/"portable_critic_screen.py",HERE/"caption_layout_transfer.py",
                      PRODUCT/"lumen_studio/shared_displacement.py",PRODUCT/"lumen_studio/particles.py",PRODUCT/"lumen_studio_scoped/training.py")})
        if (root/"protocol.json").exists() and read(root/"protocol.json")!=spec:
            raise ValueError("Registered token weighting experiment changed")
        save(root/"protocol.json",spec)
        times=read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        save(root/"pilot.json",pilot(sources,times))
        dev=run_stage(root,sources,"development",COSMOS,times)
        save(root/"screen.json",dev)
        confirmation={f:run_stage(root,sources,"confirmation",f,times) for f in (COSMOS,UNET)} if dev["passes"] else {}
        save(root/"decision.json",dict(development=dev,confirmation=confirmation,
                                         qualified=bool(confirmation) and all(r["passes"] for r in confirmation.values())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("sources",type=Path)
    a=p.parse_args()
    main(a.root,a.sources)

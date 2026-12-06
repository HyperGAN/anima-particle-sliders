"""Does coupling noise to training edit RMS improve the standard cycle28 projection adapter?"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from statistics import fmean
import sys

from effect_trials import EFFECTS, FIXED_LOW
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE, PRODUCT, launch_fit, read, save

ARMS = ("baseline", "qkvo-native-noise", "qkvo-fixed-low")
DEV = (71109,71221,71333)
FRESH = (73109,73221,73333,73443,73559)


def phase(folder, seeds):
    def fit(job):
        effect,seed,arm = job
        index = EFFECTS.index(effect) + seeds.index(seed) + ARMS.index(arm)
        gpu = index % 2
        path = folder/effect/arm/f"{seed}.json"
        path.parent.mkdir(parents=True,exist_ok=True)
        failure=path.with_suffix(".diverged.json")
        if not path.exists() and not failure.exists():
            cmd=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--seed",str(seed),"--effect",effect,"--recipe",arm,
                 "--steps","448","--extended","--located","--output",str(path)]
            with path.with_suffix(".log").open("a") as log:
                launch_fit(cmd,gpu,dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),log)
        if failure.exists():return job, dict(diverged=read(failure))
        q=read(path)
        if (q["training_method"],q["steps"],q["protocol"],q["geometry"]["critic"]) != ("stock-unified_v17",448,PROTOCOL,"paired-form-mlp"):
            raise ValueError("Control architecture or native training method changed")
        if arm!="baseline":
            info=q["mask_free"]
            expected=FIXED_LOW if arm=="qkvo-fixed-low" else info["training_edit_rms"]
            if q["actual_sigma"]!=expected or not info["projection_targets"] or info["response_scale"]!=1:
                raise ValueError("Native noise setting or generator failed to match the experiment")
        if digest(path.with_suffix(".weights")/"raw.safetensors")!=q["archive"]["raw.safetensors"]:
            raise ValueError("Native generator archive mismatch")
        return job, dict(score=q["score"],data=q["data_sha256"],sigma=q["actual_sigma"],receipt=digest(path))
    jobs=[(e,s,a) for s in seeds for e in EFFECTS for a in ARMS]
    with ThreadPoolExecutor(4) as pool:
        result = dict(pool.map(fit,jobs))
    by={}
    for seed in seeds:
        for effect in EFFECTS:
            ids={result[effect,seed,a]["data"] for a in ARMS if "data" in result[effect,seed,a]}
            if len(ids)>1:raise ValueError("Paired arms saw different fields")
        by[str(seed)]={}
        for arm in ARMS:
            effects={e:result[e,seed,arm] for e in EFFECTS}
            by[str(seed)][arm]=dict(effects=effects,score=fmean(v["score"] for v in effects.values())
                                    if all("score" in v for v in effects.values()) else None)
    return by


def main(folder):
    folder.mkdir(exist_ok=True,parents=True)
    lock=(folder/"run.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec=dict(protocol=PROTOCOL,dev=list(DEV),fresh=list(FRESH),arms=list(ARMS),effects=list(EFFECTS),fixed_low=FIXED_LOW,
        rule="Compare the all-effect mean of the adaptive noise against both fixed noise settings on each backbone. "
        "Advance on a positive mean paired gain against each control and wins on at least two of three development "
        "backbones. Confirm only at >=95 mean and >=4 of 5 wins over EACH control. Training has no masks or direct labels.",
        source={p.name:digest(p) for p in (Path(__file__),HERE/"effect_trials.py",HERE/"located_score.py",HERE/"response_units.py")})
    if (folder/"protocol.json").exists() and read(folder/"protocol.json")!=spec:raise ValueError("Protocol changed")
    save(folder/"protocol.json",spec)
    if (folder/"decision.json").exists():return
    dev=phase(folder,DEV)
    def analyze(rows):
        if any(a["score"] is None for x in rows.values() for a in x.values()):return None,{}
        means={a:fmean(r[a]["score"] for r in rows.values()) for a in ARMS}
        wins={a:sum(r["qkvo-native-noise"]["score"]>r[a]["score"] for r in rows.values()) for a in (ARMS[0],ARMS[2])}
        return means,wins
    means,wins=analyze(dev)
    advance=means is not None and all(means["qkvo-native-noise"]>means[a] and n>=2 for a,n in wins.items())
    out=dict(screen=dev,means=means,wins=wins,eligible=advance,solved=False,promoted=None)
    save(folder/"screen.json",out)
    if advance:
        fresh=phase(folder/"confirmation",FRESH)
        avg,n=analyze(fresh)
        solved=avg is not None and avg["qkvo-native-noise"]>=95 and min(n.values())>=4
        out.update(confirmation=fresh,confirmation_means=avg,confirmation_wins=n,solved=solved,
                   promoted="qkvo-native-noise" if solved else None)
    save(folder/"decision.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path)
    main(p.parse_args().folder.resolve())

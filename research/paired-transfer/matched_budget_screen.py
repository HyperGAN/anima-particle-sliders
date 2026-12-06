"""Compare 448 and 896 updates on the exact same native training trajectories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from statistics import fmean
import sys
import time

from generator_rate_screen import DEV, EFFECTS, FRESH, SCALAR_GAIN
from located_score import PROTOCOL
from located_screen import digest
from portable_critic_screen import check_pair, receipt
from reachability_screen import HERE, PRODUCT, launch_fit, read, save

ARMS = {"base-1x": ("baseline", 1), "base-2x": ("baseline", 2), "scalar-2x": (SCALAR_GAIN, 2)}


def prefix_path(sources, phase, arm, effect, seed):
    if arm == "base-2x":
        folder = sources/"cycle-incumbent-rate-control"/phase/effect/arm
    elif arm == "base-1x" and phase=="development":
        folder = sources/"cycle-mask-free-noise"/effect/"baseline"
    else:
        stage = "448" if phase=="development" else "confirmation"
        folder = sources/"cycle-scalar-rates"/stage/effect/("baseline" if arm=="base-1x" else arm)
    return folder/f"{seed}.json"


def checked(path, seed, effect, arm, steps):
    recipe, factor = ARMS[arm]
    row = receipt(path,seed,effect,recipe,steps,generator_rate_factor=factor)
    if "score" in row:
        fit = read(path)
        row.update(unit=fit["unit"]["score"], prefix=fit.get("verified_prefix"))
    return row


def collect(root, sources, phase, seeds, workers):
    rows = {str(s): {e:{} for e in EFFECTS} for s in seeds}
    def run(seed, effect, arm, gpu):
        recipe, factor = ARMS[arm]
        prior = prefix_path(sources,phase,arm,effect,seed)
        while not (prior.is_file() or prior.with_suffix(".diverged.json").is_file()):
            time.sleep(15)
        early = checked(prior, seed, effect, arm, 448)
        dest = root/phase/effect/arm/f"{seed}.json"
        if "score" not in early:
            return seed,effect,arm,dict(early=early,long=dict(diverged=True,reason="Diverged before the common midpoint"))
        dest.parent.mkdir(exist_ok=True,parents=True)
        if not (dest.exists() or dest.with_suffix(".diverged.json").exists()):
            cmd=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--recipe",recipe,"--seed",str(seed),
                 "--effect",effect,"--steps","896","--extended","--located","--generator-rate-factor",str(factor),
                 "--verify-checkpoint",str(prior),"--output",str(dest)]
            with dest.with_suffix(".log").open("a") as log:
                launch_fit(cmd,gpu,dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),log)
        long = checked(dest, seed, effect, arm, 896)
        if "score" in long and (long["prefix"]!={"steps":448,"raw":early["raw"]}
                                or long["model"]!=early["model"] or early["inputs"]!=long["inputs"]):
            raise ValueError("The longer fit did not reproduce its original 448-update weights and inputs")
        return seed,effect,arm,dict(early=early,long=long,gpu=gpu)
    with ThreadPoolExecutor(workers) as zero, ThreadPoolExecutor(workers) as one:
        futures=[]
        for i,seed in enumerate(seeds):
            for j,effect in enumerate(EFFECTS):
                for k,arm in enumerate(ARMS):
                    gpu=(i+j+k)%2
                    futures.append((zero,one)[gpu].submit(run,seed,effect,arm,gpu))
        for future in futures:
            seed,effect,arm,cell=future.result()
            rows[str(seed)][effect][arm]=cell
    for effects in rows.values():
        for cell in effects.values():
            for end in ("early","long"):
                check_pair({a:r[end] for a,r in cell.items()})
    save(root/(phase+"-evidence.json"),rows)
    return rows


def summarize(rows):
    result={}
    for arm in ARMS:
        if any("score" not in cell[arm][t] for e in rows.values() for cell in e.values() for t in ("early","long")):
            result[arm]=dict(complete=False)
            continue
        pairs={s:{t:fmean(c[arm][t]["score"] for c in e.values()) for t in ("early","long")} for s,e in rows.items()}
        deltas={s:p["long"]-p["early"] for s,p in pairs.items()}
        result[arm]=dict(complete=True,by_seed=pairs,differences=deltas,mean_change=fmean(deltas.values()),
                         means={t:fmean(p[t] for p in pairs.values()) for t in ("early","long")},
                         unit={t:fmean(c[arm][t]["unit"] for e in rows.values() for c in e.values()) for t in ("early","long")})
    return result


def main(root,sources,workers):
    root.mkdir(exist_ok=True,parents=True)
    with (root/"budget.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=dict(metric=PROTOCOL,arms=ARMS,development=list(DEV),confirmation=list(FRESH),effects=list(EFFECTS),
                      endpoints=[448,896],horizon=1024,batch=2,
                      rule="If any arm gains at least 4 calibrated points on average with gains on at least two of three development backbones, or the highest equal-budget arm changes, repeat all three longer arms on the five comparison backbones. Compare architectures only at equal budgets. Record every divergence. The ongoing Studio trial remains at 448 updates.",
                      source={str(f.relative_to(PRODUCT)):digest(f) for f in (Path(__file__),HERE/"effect_trials.py",HERE/"portable_critic_screen.py")})
        protocol["arms"]={k:list(v) for k,v in ARMS.items()}
        spec=root/"protocol.json"
        if spec.exists() and read(spec)!=protocol:
            raise ValueError("Matched-budget registration changed")
        save(spec,protocol)
        dev=summarize(collect(root,sources,"development",DEV,workers))
        complete=all(v["complete"] for v in dev.values())
        ranking_changed=complete and max(ARMS,key=lambda a:dev[a]["means"]["early"])!=max(ARMS,key=lambda a:dev[a]["means"]["long"])
        follow=ranking_changed or any(v["complete"] and v["mean_change"]>=4 and sum(d>0 for d in v["differences"].values())>=2 for v in dev.values())
        save(root/"development-scores.json",dev)
        fresh=summarize(collect(root,sources,"confirmation",FRESH,workers)) if follow else None
        save(root/"decision.json",dict(development=dev,confirmation=fresh,advanced=follow))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("sources",type=Path)
    p.add_argument("--workers-per-gpu",type=int,default=3)
    args=p.parse_args()
    main(args.output,args.sources,args.workers_per_gpu)

"""Change only the stock generator learning rate on the scalar caption slider."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import sys
import time

from located_score import PROTOCOL
from located_screen import digest
from mask_free_noise_screen import DEV
from portable_critic_screen import EFFECTS, FULL, check_pair, receipt, summarize
from reachability_screen import HERE, PRODUCT, launch_fit, read, save
from scalar_gain_screen import BASE, SCALAR_GAIN

FACTORS = {"scalar-1x":1, "scalar-2x":2, "scalar-4x":4}
ARMS = (*FACTORS, FULL, BASE)
FRESH = (87107,87313,87523,87719,87917)


def record(path, seed, effect, arm, steps, *, critic_rate_factor=1.):
    recipe = SCALAR_GAIN if arm in FACTORS else arm
    row = receipt(path,seed,effect,recipe,steps,generator_rate_factor=FACTORS.get(arm,1),critic_rate_factor=critic_rate_factor)
    if "score" in row:
        fit=read(path)
        row.update(unit_score=fit["unit"]["score"],selected_dial=fit["selected"]["strength"])
    return row


def matched(rows):
    check_pair(rows)
    scalars = [r for a,r in rows.items() if a in FACTORS and "score" in r]
    for r in scalars[1:]:
        for key in ("generator_parameters","critic_parameters","initial_state","sigma"):
            if r[key] != scalars[0][key]:
                raise ValueError("Scalar fits differ before the learning-rate intervention")
    if FULL in rows and "score" in rows[FULL] and scalars and rows[FULL]["sigma"] != scalars[0]["sigma"]:
        raise ValueError("Training-derived noise differs")


def path_for(folder, sources, seed, effect, arm):
    if arm in sources:
        return sources[arm] / effect / (SCALAR_GAIN if arm in FACTORS else arm) / f"{seed}.json"
    return folder / effect / arm / f"{seed}.json"


def phase(folder,seeds,arms,steps,sources,*,backbone=None,workers=4,separate_cards=False):
    def card(job):
        seed,effect,arm=job
        return (seeds.index(seed)+EFFECTS.index(effect)+arms.index(arm))%2
    def fit(job):
        s,e,a=job
        path=path_for(folder,sources,s,e,a)
        path.parent.mkdir(exist_ok=True,parents=True)
        if not (path.exists() or path.with_suffix(".diverged.json").exists()):
            gpu=card(job)
            recipe=SCALAR_GAIN if a in FACTORS else a
            args=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--recipe",recipe,"--effect",e,"--seed",str(s),
                  "--steps",str(steps),"--located","--extended","--output",str(path)]
            if backbone is not None:
                args.extend(["--backbone",backbone])
            if a in FACTORS:
                args.extend(["--generator-rate-factor",str(FACTORS[a])])
            with path.with_suffix(".log").open("a") as log:
                launch_fit(args,gpu,dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),log)
        record(path,s,e,a,steps)
    jobs=[(s,e,a) for s in seeds for e in EFFECTS for a in arms if a not in sources]
    if separate_cards:
        if workers<2 or workers%2:
            raise ValueError("Independent card queues require an even worker count")
        # A capacity wait on one device must leave the other device's queue runnable.
        def run_card(gpu):
            with ThreadPoolExecutor(workers//2) as pool:
                list(pool.map(fit,[job for job in jobs if card(job)==gpu]))
        with ThreadPoolExecutor(2) as dispatchers:
            list(dispatchers.map(run_card,(0,1)))
    else:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(fit,jobs))
    rows={}
    for seed in seeds:
        rows[str(seed)]={}
        for effect in EFFECTS:
            cell={}
            for a in arms:
                path=path_for(folder,sources,seed,effect,a)
                while not (path.exists() or path.with_suffix(".diverged.json").exists()):
                    time.sleep(15)
                cell[a]=record(path,seed,effect,a,steps)
                if backbone is not None:
                    doc = read(path if "score" in cell[a] else path.with_suffix(".diverged.json"))
                    if doc.get("backbone") != backbone or ("score" in cell[a] and
                            cell[a]["model"] != dict(model=backbone,seed=seed,protocol="multi-effect-v1")):
                        raise ValueError("Unexpected frozen backbone in the rate comparison")
            matched(cell)
            rows[str(seed)][effect]=cell
    return rows,summarize(rows,arms)


def beats(summary,arm,required):
    m=summary["means"]
    return all(m[a] is not None and m[arm] is not None and m[arm]>m[a] and
               sum(seed[arm]>seed[a] for seed in summary["by_seed"].values())>=required
               for a in ("scalar-1x",FULL,BASE))


def main(out,pilot,original_pilot,early,scalar,full,base):
    out.mkdir(exist_ok=True,parents=True)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        actual={a:record(pilot/f"rate-{f}.json",75131,"constant",a,1) for a,f in FACTORS.items()}
        matched(actual)
        legacy=record(original_pilot/(SCALAR_GAIN+".json"),75131,"constant","scalar-1x",1)
        if (legacy["raw"],legacy["score"]) != (actual["scalar-1x"]["raw"],actual["scalar-1x"]["score"]):
            raise ValueError("New baseline differs from the original one-update native fit")
        spec=dict(metric=PROTOCOL,dev=list(DEV),fresh=list(FRESH),arms=list(ARMS),factors=FACTORS,preflight=actual,
                  early_updates=48,final_updates=448,batch=2,schedule_horizon=1024,
                  optimizer="Generator rates 0.00075, 0.0015 and 0.003. Critic stays at 0.009 and particle prior at 0.03.",
                  selection="The 48-update rank measures acquisition only. After 448 updates, advance the faster learning "
                            "rate with highest mean that beats the scalar, full caption and product base on the mean and "
                            "at least two of three backbones. Qualify at 95 mean and four of five wins over each on fresh backbones.",
                  source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"effect_trials.py",
                             HERE/"portable_critic_screen.py",HERE/"located_archive.py",HERE/"located_score.py")})
        if (out/"protocol.json").is_file() and read(out/"protocol.json")!=spec:
            raise ValueError("Registered generator-rate comparison changed")
        save(out/"protocol.json",spec)
        if (out/"decision.json").is_file():
            return
        short,short_summary=phase(out/"48",DEV,ARMS,48,{BASE:early,FULL:early})
        save(out/"early-evidence.json",short)
        save(out/"early-scores.json",short_summary)
        dev,summary=phase(out/"448",DEV,ARMS,448,{"scalar-1x":scalar,FULL:full,BASE:base})
        eligible=[a for a in ("scalar-2x","scalar-4x") if beats(summary,a,2)]
        result=dict(early=short_summary,screen=summary,eligible=eligible,solved=False,promoted=None)
        save(out/"development-evidence.json",dev)
        save(out/"screen.json",result)
        if eligible:
            chosen=max(eligible,key=lambda a:summary["means"][a])
            fresh,confirmation=phase(out/"confirmation",FRESH,(chosen,"scalar-1x",FULL,BASE),448,{})
            qualified=confirmation["means"][chosen] is not None and confirmation["means"][chosen]>=95 and beats(confirmation,chosen,4)
            result.update(confirmation=confirmation,chosen=chosen,solved=qualified,promoted=chosen if qualified else None)
            save(out/"confirmation-evidence.json",fresh)
        save(out/"decision.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("out","pilot","original_pilot","early","scalar","full","base"):
        parser.add_argument(n,type=Path)
    main(**{k:v.resolve() for k,v in vars(parser.parse_args()).items()})

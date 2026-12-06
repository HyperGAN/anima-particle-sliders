"""Cross the caption grid with generator rate using frozen product and scalar controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import sys
import time

from generator_rate_screen import DEV, EFFECTS, FRESH, FULL, record
from located_screen import digest
from portable_critic_screen import check_pair, receipt, summarize
from reachability_screen import HERE, launch_fit, read, save
from scalar_gain_screen import BASE, validate_generators

GRIDS = {"grid-2x": 2, "grid-4x": 4}
ARMS = (*GRIDS, "scalar-2x", "scalar-4x", FULL, BASE)


def grid_result(path, seed, effect, factor, steps=448):
    return receipt(path, seed, effect, FULL, steps, generator_rate_factor=factor)


def path_for(root, rates, finalists, fresh, seed, effect, arm):
    if arm in GRIDS:
        folder = root / ("confirmation" if fresh else "development")
    elif not fresh:
        if arm in (BASE, FULL):
            folder = rates.parent / ("cycle-mask-free-noise" if arm == BASE else "cycle-portability-reference")
        else:
            folder = rates / "448"
    else:
        folder = finalists if arm == "scalar-4x" else rates / "confirmation"
    return folder / effect / arm / f"{seed}.json"


def phase(root, rates, finalists, fresh):
    seeds = FRESH if fresh else DEV
    def path(s,e,a):
        return path_for(root,rates,finalists,fresh,s,e,a)
    def run(job):
        seed,effect,arm=job
        dest=path(seed,effect,arm)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not (dest.exists() or dest.with_suffix(".diverged.json").exists()):
            gpu=(seeds.index(seed)+EFFECTS.index(effect)+tuple(GRIDS).index(arm))%2
            cmd=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--seed",str(seed),"--effect",effect,"--recipe",FULL,
                 "--located","--extended","--steps","448","--generator-rate-factor",str(GRIDS[arm]),"--output",str(dest)]
            with dest.with_suffix(".log").open("a") as stream:
                launch_fit(cmd,gpu,dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stream)
        grid_result(dest,seed,effect,GRIDS[arm])
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run,[(s,e,a) for s in seeds for e in EFFECTS for a in GRIDS]))
    rows={}
    for seed in seeds:
        rows[str(seed)]={}
        for effect in EFFECTS:
            cell={}
            for arm in ARMS:
                f=path(seed,effect,arm)
                while not (f.exists() or f.with_suffix(".diverged.json").exists()):
                    time.sleep(15)
                cell[arm]=(grid_result(f,seed,effect,GRIDS[arm]) if arm in GRIDS
                           else record(f,seed,effect,arm,448))
            check_pair(cell)
            captions=[r for a,r in cell.items() if a!=BASE and "score" in r]
            if len({(r["sigma"],r["critic_parameters"]) for r in captions})>1:
                raise ValueError("Noise or critic initialization differs")
            for grid,factor in GRIDS.items():
                scalar=f"scalar-{factor}x"
                if "score" in cell[grid] and "score" in cell[scalar]:
                    validate_generators(path(seed,effect,scalar),path(seed,effect,grid))
            rows[str(seed)][effect]=cell
    return rows,summarize(rows,ARMS)


def main(root,rates,finalists):
    root.mkdir(exist_ok=True,parents=True)
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=dict(metric="located-effect-transition-v2",model="one-block Cosmos",updates=448,batch_size=2,
                  development=list(DEV),confirmation=list(FRESH),arms=list(ARMS),effects=list(EFFECTS),
                  source={p.name:digest(p) for p in (Path(__file__),HERE/"effect_trials.py",HERE/"portable_critic_screen.py")},
                  comparison="Report both shapes at the same two rates, all per-backbone scores and matched controls. "
                             "Compare the equal-weight mean of the three effects. A higher fresh mean and four of "
                             "five paired wins against each other finalist and the paired base support a unique relative winner.")
        if (root/"protocol.json").is_file() and spec!=read(root/"protocol.json"):
            raise ValueError("The registered comparison changed")
        save(root/"protocol.json",spec)
        if (root/"decision.json").exists():
            return
        for fresh,stage in ((False,"development"),(True,"confirmation")):
            rows,summary=phase(root,rates,finalists,fresh)
            save(root/(stage+"-evidence.json"),rows)
            save(root/(stage+"-scores.json"),summary)
        means=summary["means"]
        supported=[]
        for a in (*GRIDS,"scalar-2x","scalar-4x"):
            others=[k for k in ARMS if k!=a]
            if means[a] is not None and all(means[k] is not None and means[a]>means[k] and
                    sum(v[a]>v[k] for v in summary["by_seed"].values())>=4 for k in others):
                supported.append(a)
        save(root/"decision.json",dict(fresh=summary,supported=supported))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("output","rates","finalists"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    main(args.output.resolve(),args.rates.resolve(),args.finalists.resolve())

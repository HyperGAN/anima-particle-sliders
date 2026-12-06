"""Does the grid-free 2x contender need a continuing slope bound on its quadratic critic?"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import sys

from safetensors import safe_open

from effect_trials import INITIAL_NORM_ONLY, SCALAR_GAIN
from generator_rate_screen import DEV, EFFECTS, FRESH
from located_score import PROTOCOL
from located_screen import digest
from portable_critic_screen import check_pair, receipt, summarize
from reachability_screen import HERE, launch_fit, read, save


def fit(path, recipe, seed, effect, steps, gpu, *, backbone=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.with_suffix(".diverged.json").exists():
        return
    args=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--recipe",recipe,"--seed",str(seed),
          "--effect",effect,"--steps",str(steps),"--located","--extended","--generator-rate-factor","2","--output",str(path)]
    if backbone is not None:
        args.extend(["--backbone", backbone])
    with path.with_suffix(".log").open("a") as log:
        launch_fit(args,gpu,dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),log)


def audit(path,recipe,seed,effect,steps):
    row=receipt(path,seed,effect,recipe,steps,generator_rate_factor=2)
    if "score" not in row:
        return row
    raw=read(path)
    geometry=raw["geometry"]
    active=recipe==SCALAR_GAIN
    if (geometry["spectral_norm"] is not active or geometry["spatial_mask"] is not False
            or geometry["field_gain"]!="one-learned-scalar"
            or (not active and geometry.get("critic_normalization")!="initial-effective-matrices-only")):
        raise ValueError("Different normalization or generator")
    with safe_open(path.with_suffix(".weights")/"critic.safetensors",framework="pt") as f:
        for layer in ("self_term","cross_term"):
            keys={name.split(".",1)[1] for name in f.keys() if name.startswith(layer+".")}
            if keys!=({"weight_orig","weight_u","weight_v"} if active else {"weight"}):
                raise ValueError("The fitted quadratic matrices do not implement the registered comparison")
    return dict(**row,unit_score=raw["unit"]["score"],selected_dial=raw["selected"]["strength"])


def compare_initialization(cell):
    check_pair(cell)
    a,b=cell.values()
    if "score" in a and "score" in b and (a["generator_parameters"]!=b["generator_parameters"]
            or a["initial_state"]["generator"]!=b["initial_state"]["generator"] or a["sigma"]!=b["sigma"]):
        raise ValueError("Different initial generator or noise")


def phase(root,reference,seeds):
    def one(task):
        i,seed,j,effect=task
        filename=f"{seed}.json"
        path=root/effect/INITIAL_NORM_ONLY/filename
        fit(path,INITIAL_NORM_ONLY,seed,effect,448,(i+j)%2)
        cell={"stock":audit(reference/effect/"scalar-2x"/filename,SCALAR_GAIN,seed,effect,448),
              "initial_only":audit(path,INITIAL_NORM_ONLY,seed,effect,448)}
        compare_initialization(cell)
        return seed,effect,cell
    rows={str(s):{} for s in seeds}
    tasks=[(i,s,j,e) for i,s in enumerate(seeds) for j,e in enumerate(EFFECTS)]
    with ThreadPoolExecutor(4) as pool:
        for s,e,cell in pool.map(one,tasks):
            rows[str(s)][e]=cell
    scores=summarize(rows,("stock","initial_only"))
    save(root/"evidence.json",rows)
    save(root/"scores.json",scores)
    return scores


def wins(scores):
    if None in scores["means"].values():
        return None
    return sum(v["initial_only"]>v["stock"] for v in scores["by_seed"].values())


def main(root,previous):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source_files=(Path(__file__),HERE/"effect_trials.py",HERE/"portable_critic_screen.py",
                      HERE.parents[1]/"lumen_studio_scoped/training.py",HERE.parents[1]/"lumen_studio/edit_coordinate_critic.py")
        rule=dict(metric=PROTOCOL,dev=list(DEV),confirmation=list(FRESH),effects=list(EFFECTS),updates=448,
                  rates=dict(g=.0015,d=.009,particle=.03),batch=2,horizon=1024,
                  intervention="Materialize both critic matrices at their first native effective weight before optimizer creation. Their weights are unconstrained throughout training.",
                  selection="Advance the plain critic if its mean is higher and it wins on at least two of three development backbones. To favor removing normalization require a higher fresh mean and at least four of five fresh backbone wins. Record every divergence.",
                  source={str(f.relative_to(HERE.parents[1])):digest(f) for f in source_files})
        path=root/"protocol.json"
        if path.exists() and read(path)!=rule:
            raise ValueError("Registered scalar critic test changed")
        save(path,rule)
        pilot={}
        for recipe in (SCALAR_GAIN,INITIAL_NORM_ONLY):
            file=root/"pilot"/(recipe+".json")
            fit(file,recipe,75131,"constant",1,1)
            pilot[recipe]=audit(file,recipe,75131,"constant",1)
        compare_initialization(pilot)
        reference=audit(previous.parent/"cycle-scalar-rates-pilot/rate-2.json",SCALAR_GAIN,75131,"constant",1)
        old=pilot[SCALAR_GAIN]
        if (old["raw"],old["score"])!=(reference["raw"],reference["score"]):
            raise ValueError("Stock replay differs from the archived one-update control")
        save(root/"pilot.json",pilot)
        scores=phase(root/"development",previous/"448",DEV)
        count=wins(scores)
        ahead=count is not None and count>=2 and scores["means"]["initial_only"]>scores["means"]["stock"]
        verdict=dict(development=scores,advanced=ahead,confirmation=None,favor_removing=False)
        if ahead:
            fresh=phase(root/"confirmation",previous/"confirmation",FRESH)
            count=wins(fresh)
            verdict.update(confirmation=fresh,favor_removing=count is not None and count>=4 and fresh["means"]["initial_only"]>fresh["means"]["stock"])
        save(root/"decision.json",verdict)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("previous",type=Path)
    args=parser.parse_args()
    main(args.output,args.previous)

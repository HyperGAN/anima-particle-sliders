"""Test both grid-free finalists on a U-Net and Cosmos using identical ten-step scene fixtures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import sys
import time

from generator_rate_screen import EFFECTS, SCALAR_GAIN, matched
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE, PRODUCT, launch_fit, read, save
from studio_trajectory_screen import ARMS, STAGES, checked_fit, summarize
from toy import COSMOS, UNET

SEEDS = STAGES["confirmation"]


def files(root,seed,effect,arm):
    return root/"confirmation"/effect/arm/f"{seed}.json"


def compare_inputs(d, u):
    if "score" in d and "score" in u and (
            d["data"] != u["data"] or d["teacher"] == u["teacher"] or d["model"] == u["model"]):
        raise ValueError("Expected the same neutral scenes and different backbone-specific teachers")


def pilot(sources,times):
    u={a:checked_fit(sources/"cycle-tenstep-unet-pilot"/(a+".json"),75131,"constant",a,times,1,backbone=UNET)
       for a in ARMS}
    matched(u)
    for a in ("baseline","scalar-2x"):
        d=checked_fit(sources/"cycle-studio-tenstep-pilot"/("studio10-"+a+".json"),75131,"constant",a,times,1)
        compare_inputs(d,u[a])
    return u


def evidence(root,source,times):
    data={name:{} for name in (COSMOS,UNET)}
    for seed in SEEDS:
        for group in data.values():
            group[str(seed)]={}
        for effect in EFFECTS:
            for name,folder in ((COSMOS,source),(UNET,root)):
                cell={a:checked_fit(files(folder,seed,effect,a),seed,effect,a,times,backbone=name) for a in ARMS}
                matched(cell)
                data[name][str(seed)][effect]=cell
            for arm in ARMS:
                compare_inputs(data[COSMOS][str(seed)][effect][arm],data[UNET][str(seed)][effect][arm])
    return data


def report(data):
    families={k:summarize(rows) for k,rows in data.items()}
    higher={}
    for family,arms in families.items():
        if arms["scalar-2x"]["complete"] and arms["scalar-4x"]["complete"]:
            two,four=arms["scalar-2x"],arms["scalar-4x"]
            higher[family]=dict(four_minus_two=four["mean"]-two["mean"],
                                wins_for_four=sum(v>two["by_seed"][s] for s,v in four["by_seed"].items()))
    portable=[a for a in ARMS[1:] if all((d:=rows[a].get("versus_base")) and d["mean"]>0 and d["wins"]>=4
                                         for rows in families.values())]
    return dict(families=families,four_versus_two=higher,supported_on_both=portable)


def main(root,sources):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source=sources/"cycle-studio-tenstep"
        times=read(source/"pilot.json")["teacher_timesteps"]
        proto=dict(metric=PROTOCOL,families=[COSMOS,UNET],arms=list(ARMS),seeds=list(SEEDS),effects=list(EFFECTS),
                   trial="Train a separate adapter for each frozen model, effect and recipe using the sixteen-scene, 320-field, ten-step Studio trajectory protocol. Both backbone families get the same underlying random scene fixtures. Each backbone supplies its own teacher fields. All fits receive 448 stock adversarial updates.",
                   rule="Support portability of a scalar recipe if it beats the shipped paired baseline in mean score and on four of five matched backbones in each family. Report the signed four-versus-two rate difference in each family as well as scores at nominal strength. Do not pool families to choose a universal rate.",
                   source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"effect_trials.py",HERE/"toy.py",
                           HERE/"studio_trajectory_screen.py",PRODUCT/"lumen_studio_scoped/training.py")})
        path=root/"protocol.json"
        if path.exists() and read(path)!=proto:
            raise ValueError("Registered portability study changed")
        save(path,proto)
        save(root/"pilot.json",pilot(sources,times))
        def fit(seed,effect,arm,gpu):
            dest=files(root,seed,effect,arm)
            dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.is_file() or dest.with_suffix(".diverged.json").is_file():
                return
            args=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--seed",str(seed),"--effect",effect,"--recipe",
                  "baseline" if arm=="baseline" else SCALAR_GAIN,"--backbone",UNET,"--training-scenes","16","--steps","448",
                  "--trajectory-schedule","studio10","--extended","--located","--output",str(dest)]
            if arm!="baseline":
                args+=["--generator-rate-factor","2" if arm=="scalar-2x" else "4"]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),ANIMA_TOY_MAX_ACTIVE_FITS=str((3,7)[gpu]))
            with dest.with_suffix(".log").open("a") as log:
                launch_fit(args,gpu,env,log)
        futures=[]
        with ThreadPoolExecutor(3) as zero, ThreadPoolExecutor(7) as one:
            for i,seed in enumerate(SEEDS):
                for j,effect in enumerate(EFFECTS):
                    gpu=0 if (3*i+j)%4==0 else 1
                    for arm in ARMS:
                        futures.append((zero,one)[gpu].submit(fit,seed,effect,arm,gpu))
            for future in futures:
                future.result()
        while not (source/"decision.json").exists():
            time.sleep(15)
        data=evidence(root,source,times)
        save(root/"evidence.json",data)
        save(root/"decision.json",report(data))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","sources"):
        parser.add_argument(k,type=Path)
    a=parser.parse_args()
    main(a.root,a.sources)

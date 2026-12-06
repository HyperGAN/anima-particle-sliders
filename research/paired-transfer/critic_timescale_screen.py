"""Measure the interaction of generator and critic learning rates in the grid-free paired model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from itertools import product
import os
from pathlib import Path
from statistics import fmean
import sys

from generator_rate_screen import DEV,EFFECTS,SCALAR_GAIN
from located_score import PROTOCOL
from located_screen import digest
from portable_critic_screen import check_pair
from reachability_screen import HERE,PRODUCT,launch_fit,read,save
from studio_trajectory_screen import checked_fit

FRESH=(461127,462281,463367,464413,465521)
CONTROL=((2,1.),(4,1.))
EXPERIMENTS=tuple(product((2,4),(.5,2.)))
GRID=(*CONTROL,*EXPERIMENTS)


def label(arm):
    g,d=arm
    return f"g{g}-d{d:g}"


def matched(cells):
    check_pair(cells)
    ok=[v for v in cells.values() if "score" in v]
    for row in ok[1:]:
        if any(row[k]!=ok[0][k] for k in ("sigma","generator_parameters","critic_parameters","initial_state")):
            raise ValueError("The optimizer comparison did not start from the same complete architecture")


def verify_pilot(sources,times):
    root=sources/"cycle-critic-timescale-pilot"
    rows={label(arm):checked_fit(root/(label(arm)+".json"),75131,"constant","scalar-"+str(arm[0])+"x",times,1,
                                critic_rate_factor=arm[1]) for arm in GRID}
    matched(rows)
    original=checked_fit(sources/"cycle-studio-tenstep-pilot/studio10-scalar-2x.json",75131,"constant","scalar-2x",times,1)
    if any(rows["g2-d1"][k]!=original[k] for k in ("score","unit_score","raw","inputs","teacher","initial_state")):
        raise ValueError("The unchanged optimizer rates failed exact one-update replay")
    return rows


def destination(root,sources,phase,seed,effect,arm):
    if phase=="development" and arm in CONTROL:
        return sources/"cycle-studio-tenstep"/phase/effect/f"scalar-{arm[0]}x"/f"{seed}.json"
    return root/phase/effect/label(arm)/f"{seed}.json"


def evidence(root,sources,phase,seeds,arms,times):
    rows={}
    for seed in seeds:
        cells={}
        for effect in EFFECTS:
            cell={label(a):checked_fit(destination(root,sources,phase,seed,effect,a),seed,effect,f"scalar-{a[0]}x",times,
                                       critic_rate_factor=a[1]) for a in arms}
            matched(cell)
            cells[effect]=cell
        rows[str(seed)]=cells
    return rows


def summarize(rows,arms):
    table={}
    for arm in arms:
        name=label(arm)
        cells=[v[name] for by in rows.values() for v in by.values()]
        if any("score" not in row for row in cells):
            table[name]=dict(complete=False)
            continue
        table[name]=dict(complete=True,mean=fmean(v["score"] for v in cells),nominal=fmean(v["unit_score"] for v in cells),
                         effects={e:fmean(c[e][name]["score"] for c in rows.values()) for e in EFFECTS},
                         seeds={s:fmean(v[name]["score"] for v in records.values()) for s,records in rows.items()})
    return table


def passes(table,arm,wins):
    row=table[label(arm)]
    controls=[table[label(c)] for c in CONTROL]
    if not row["complete"] or not all(c["complete"] for c in controls):
        return False
    same_g=table[label((arm[0],1.))]
    return (all(row["mean"]>=c["mean"]+1 and row["nominal"]>=c["nominal"]-1
                and sum(v>c["seeds"][s] for s,v in row["seeds"].items())>=wins for c in controls)
            and all(row["effects"][e]>=same_g["effects"][e]-2 for e in EFFECTS))


def phase(root,sources,name,seeds,arms,times):
    def fit(seed,effect,arm,gpu):
        path=destination(root,sources,name,seed,effect,arm)
        if name=="development" and arm in CONTROL:
            if not path.is_file() and not path.with_suffix(".diverged.json").is_file():
                raise ValueError("The matched ten-step development control has not finished")
            return
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() or path.with_suffix(".diverged.json").exists():
            return
        args=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--effect",effect,"--seed",str(seed),"--recipe",SCALAR_GAIN,
              "--generator-rate-factor",str(arm[0]),"--critic-rate-factor",str(arm[1]),"--training-scenes","16",
              "--trajectory-schedule","studio10","--steps","448","--located","--extended","--output",str(path)]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),ANIMA_TOY_MAX_ACTIVE_FITS=str((3,7)[gpu]))
        with path.with_suffix(".log").open("a") as log:
            launch_fit(args,gpu,env,log)
    futures=[]
    with ThreadPoolExecutor(3) as zero,ThreadPoolExecutor(7) as one:
        for i,seed in enumerate(seeds):
            for j,effect in enumerate(EFFECTS):
                gpu=0 if (3*i+j)%4==0 else 1
                for arm in arms:
                    futures.append((zero,one)[gpu].submit(fit,seed,effect,arm,gpu))
        for future in futures:
            future.result()
    rows=evidence(root,sources,name,seeds,arms,times)
    save(root/(name+"-evidence.json"),rows)
    return summarize(rows,arms)


def main(root,sources):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        times=read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        protocol=dict(metric=PROTOCOL,arms={label(a):dict(g=.00075*a[0],d=.009*a[1],particle=.03) for a in GRID},
                      development=list(DEV),confirmation=list(FRESH),effects=list(EFFECTS),
                      training="Same ten-step grid-free 2× or 4× caption architecture, sixteen native teacher pairs, 448 stock updates, batch two, RAW and training-RMS noise. Only the measured generator or critic learning rate varies. Both normalized quadratic matrices are retained.",
                      advance="Require calibrated mean at least +1 over each existing generator rate at standard critic rate, nominal within one point or better against both, and paired wins against each on two of three development backbones. No effect may fall more than two points below the same generator at standard critic rate. Advance only the highest calibrated mean among eligible settings. Break an exact tie by lower D then lower G. Repeat the same gates with four wins on five new seeds and fresh one-to-one controls. These exploratory optimizers do not change the registered Studio arms.",
                      source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"effect_trials.py",HERE/"located_archive.py",
                              HERE/"portable_critic_screen.py",HERE/"generator_rate_screen.py",HERE/"studio_trajectory_screen.py",PRODUCT/"lumen_studio_scoped/training.py")})
        path=root/"protocol.json"
        if path.exists() and read(path)!=protocol:
            raise ValueError("Registered timescale study changed")
        save(path,protocol)
        save(root/"pilot.json",verify_pilot(sources,times))
        dev=phase(root,sources,"development",DEV,GRID,times)
        eligible=[a for a in EXPERIMENTS if passes(dev,a,2)]
        selected=max(eligible,key=lambda a:(dev[label(a)]["mean"],-a[1],-a[0])) if eligible else None
        result=dict(development=dev,eligible=[label(a) for a in eligible],selected=label(selected) if selected else None,
                    confirmed=False,solved=False)
        save(root/"screen.json",result)
        if selected:
            conf=phase(root,sources,"confirmation",FRESH,(*CONTROL,selected),times)
            passed=passes(conf,selected,4)
            result.update(confirmation=conf,confirmed=passed,solved=passed and conf[label(selected)]["mean"]>=95)
        save(root/"decision.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("sources",type=Path)
    a=parser.parse_args()
    main(a.root,a.sources)

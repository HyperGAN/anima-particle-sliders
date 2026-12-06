"""Repeat the complete ten-step comparison with Studio's fixed seed for every native fit."""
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
from studio_trajectory_screen import ARMS, checked_fit
from two_backbone_trajectory import COSMOS, UNET, SEEDS, compare_inputs, files, report

FIT_SEED = 1
FAMILIES = (COSMOS,UNET)


def fixed_inputs(a,b):
    if "score" in a and "score" in b:
        if any(a[k] != b[k] for k in ("data","model","teacher","inputs","sigma")):
            raise ValueError("Refitting changed the frozen model, panels, targets or noise")


def pilot(sources,times):
    pilots = {}
    root = sources/"cycle-studio-fit-seed-pilot"
    for family in FAMILIES:
        old = (sources/"cycle-studio-tenstep-pilot/studio10-scalar-2x.json" if family == COSMOS else
               sources/"cycle-tenstep-unet-pilot/scalar-2x.json")
        original = checked_fit(old,75131,"constant","scalar-2x",times,1,backbone=family)
        repeated = {}
        for fit in (75131,FIT_SEED):
            row = checked_fit(root/f"{family}-{fit}.json",75131,"constant","scalar-2x",times,1,backbone=family,fit_seed=fit)
            fixed_inputs(original,row)
            if fit == 75131 and any(original[k] != row[k] for k in ("score","unit_score","initial_state","raw")):
                raise ValueError("Explicit original fit seed changed the original weights or score")
            if fit == FIT_SEED and (row["raw"] == original["raw"] or row["initial_state"] == original["initial_state"]):
                raise ValueError("Independent fit seed had no effect on initialization or RAW")
            repeated[str(fit)] = row
        pilots[family] = repeated
    return pilots


def collect(root,sources,times):
    initial = {}
    repeat = {}
    for model in FAMILIES:
        initial[model],repeat[model] = {},{}
        original = sources/("cycle-studio-tenstep" if model == COSMOS else "cycle-tenstep-backbones")
        for seed in SEEDS:
            initial[model][str(seed)],repeat[model][str(seed)] = {},{}
            for effect in EFFECTS:
                before = {a:checked_fit(files(original,seed,effect,a),seed,effect,a,times,backbone=model) for a in ARMS}
                after = {a:checked_fit(files(root/model,seed,effect,a),seed,effect,a,times,backbone=model,fit_seed=FIT_SEED) for a in ARMS}
                matched(before)
                matched(after)
                for arm in ARMS:
                    fixed_inputs(before[arm],after[arm])
                initial[model][str(seed)][effect] = before
                repeat[model][str(seed)][effect] = after
    for seed in SEEDS:
        for effect in EFFECTS:
            for arm in ARMS:
                compare_inputs(repeat[COSMOS][str(seed)][effect][arm],repeat[UNET][str(seed)][effect][arm])
    return dict(original=initial,studio=repeat)


def decision(data):
    reports = {mode:report(cells) for mode,cells in data.items()}
    stable = [a for a in ARMS[1:] if all(a in r["supported_on_both"] for r in reports.values())]
    return dict(by_fit_seed=reports,supported_at_both_initializations=stable)


def main(root,sources):
    root.mkdir(exist_ok=True,parents=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol = dict(metric=PROTOCOL, seeds=list(SEEDS), families=list(FAMILIES), effects=list(EFFECTS),
                        arms=list(ARMS),fit_seed=FIT_SEED,
                        trial="Repeat all 90 ten-step, sixteen-teacher, 448-update fits using Studio's seed 1. Compare each repeat to its completed matched fit with the original model-specific training seed. The frozen backbone, scenes, native teachers and held-out data stay fixed. Training initialization, native batch draws and perturbation noise follow the new seed together.",
                        rule="For each model family and each fit-seed setting separately, require a candidate to beat the paired base in mean and on at least four of five frozen backbones. Report all calibrated and nominal scores and the signed 4x minus 2x difference by family. An existing fixed rate is robust to these seeds only if it clears both families in both settings.",
                        sources={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"effect_trials.py",HERE/"located_archive.py",
                                 HERE/"portable_critic_screen.py",HERE/"studio_trajectory_screen.py",HERE/"two_backbone_trajectory.py",
                                 HERE/"generator_rate_screen.py")})
        if (root/"protocol.json").exists() and read(root/"protocol.json") != protocol:
            raise ValueError("The fixed-seed comparison changed")
        save(root/"protocol.json",protocol)
        times = read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        save(root/"pilot.json",pilot(sources,times))

        def fit(model,seed,effect,arm,gpu):
            output = files(root/model,seed,effect,arm)
            output.parent.mkdir(parents=True,exist_ok=True)
            if output.exists() or output.with_suffix(".diverged.json").exists():
                checked_fit(output,seed,effect,arm,times,backbone=model,fit_seed=FIT_SEED)
                return
            cmd = [sys.executable,"-u",str(HERE/"effect_trials.py"),"--seed",str(seed),"--fit-seed",str(FIT_SEED),
                   "--backbone",model,"--effect",effect,"--steps","448","--training-scenes","16",
                   "--trajectory-schedule","studio10","--extended","--located","--output",str(output),
                   "--recipe","baseline" if arm=="baseline" else SCALAR_GAIN]
            if arm != "baseline":
                cmd += ["--generator-rate-factor","2" if arm=="scalar-2x" else "4"]
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),ANIMA_TOY_MAX_ACTIVE_FITS=str((3,7)[gpu]))
            with output.with_suffix(".log").open("a") as log:
                launch_fit(cmd,gpu,env,log)
            checked_fit(output,seed,effect,arm,times,backbone=model,fit_seed=FIT_SEED)

        futures = []
        with ThreadPoolExecutor(3) as zero, ThreadPoolExecutor(7) as one:
            for i,seed in enumerate(SEEDS):
                for j,effect in enumerate(EFFECTS):
                    for k,model in enumerate(FAMILIES):
                        for arm in ARMS:
                            gpu = 0 if (i*3+j+k)%4 == 0 else 1
                            futures.append((zero,one)[gpu].submit(fit,model,seed,effect,arm,gpu))
            for future in futures:
                future.result()
        while not (sources/"cycle-tenstep-backbones/decision.json").is_file():
            time.sleep(20)
        data = collect(root,sources,times)
        save(root/"evidence.json",data)
        save(root/"decision.json",decision(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("sources",type=Path)
    a=p.parse_args()
    main(a.root,a.sources)

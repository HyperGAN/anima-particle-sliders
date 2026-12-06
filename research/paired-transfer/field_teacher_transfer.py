"""Compare the two portable rates and shipped base on effects generated outside caption space."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from queue import Empty, Queue
from statistics import fmean
import sys

from caption_layout_transfer import ARMS, COSMOS, FAMILIES, FIT_SEED, SEEDS, check, compare_inputs, files, matched
from effect_trials import FIELD_EFFECTS, SCALAR_GAIN
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE, PRODUCT, launch_fit, read, save

BASE, TWO, FOUR = ARMS


def checked(path, seed, effect, arm, family, times, steps=448):
    row = check(path, seed, effect, arm, family, times, steps)
    if "score" in row:
        fit = read(path)
        description = dict(effect=effect, destination_channel=0, source_channel=1 if effect=="field-shear" else None,
                           uses_neutral_caption=True, spatially_uniform_operator=True)
        norm = fit["train_norm"]
        if fit.get("teacher_field_effect") != description or not .975 < norm["actual"] / norm["reference"] < 1.025:
            raise ValueError("Teacher does not match the registered operator or training endpoint magnitude")
        row.update(field_teacher=description, train_norm=norm)
    return row


def run_fit(path, seed, effect, arm, family, gpu, steps, *, teacher_mixture="all-full"):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.with_suffix(".diverged.json").exists():
        return
    command = [sys.executable, "-u", str(HERE/"effect_trials.py"), "--seed", str(seed),
               "--fit-seed", str(FIT_SEED), "--backbone", family, "--effect", effect,
               "--recipe", "baseline" if arm==BASE else SCALAR_GAIN, "--steps", str(steps),
               "--training-scenes", "16", "--trajectory-schedule", "studio10", "--extended", "--located",
               "--output", str(path)]
    if teacher_mixture != "all-full":
        command += ["--teacher-mixture",teacher_mixture]
    if arm != BASE:
        command += ["--generator-rate-factor", "2" if arm==TWO else "4"]
    with path.with_suffix(".log").open("a") as log:
        launch_fit(command, gpu, dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                                     ANIMA_TOY_MAX_ACTIVE_FITS=str((3,7)[gpu])), log)


def pilot(root, sources, times):
    rows = {}
    for family in FAMILIES:
        rows[family] = {}
        for effect in ("constant", *FIELD_EFFECTS):
            path = root/"pilot"/family/(effect+".json")
            if effect == "constant":
                prior = sources/"cycle-studio-fit-seed-pilot"/(family+"-1.json")
                now, before = (check(p,75131,effect,TWO,family,times,1) for p in (path,prior))
                for key in ("raw","teacher","data","score","initial_state"):
                    if now[key] != before[key]:
                        raise ValueError("Original caption teacher failed to reproduce")
            else:
                now = checked(path,75131,effect,TWO,family,times,1)
            if "score" not in now:
                raise ValueError("A native teacher preflight diverged")
            rows[family][effect] = now
        check_sources(rows[family])
    return rows


def check_sources(rows):
    complete = [r for r in rows.values() if "score" in r]
    if len({r["data"] for r in complete}) > 1 or len({r["teacher"] for r in complete}) != len(complete):
        raise ValueError("The three teachers require shared neutral inputs and distinct target fields")
    if complete:
        reference = complete[0]["train_norm"]["reference"] if "train_norm" in complete[0] else None
        if reference and any(r.get("train_norm",{}).get("reference", reference)!=reference for r in complete):
            raise ValueError("Training magnitude references differ")


def evidence(root, sources, times):
    result = {}
    for family in FAMILIES:
        result[family] = {}
        for seed in SEEDS:
            cells = {}
            for effect in ("constant", *FIELD_EFFECTS):
                group = {}
                for arm in ARMS:
                    if effect == "constant":
                        path = files(sources/"cycle-studio-fit-seed"/family,seed,effect,arm)
                        row = check(path,seed,effect,arm,family,times)
                        if "score" in row:
                            row.update(train_norm=read(path)["train_norm"])
                    else:
                        path = files(root/family,seed,effect,arm)
                        row = checked(path,seed,effect,arm,family,times)
                    group[arm] = row
                matched(group)
                cells[effect] = group
            for arm in ARMS:
                check_sources({effect:group[arm] for effect,group in cells.items()})
            result[family][str(seed)] = cells
    for seed in SEEDS:
        for effect in ("constant", *FIELD_EFFECTS):
            for arm in ARMS:
                compare_inputs(*(result[family][str(seed)][effect][arm] for family in FAMILIES))
    return result


def summarize(rows):
    summary = {}
    for family, models in rows.items():
        summary[family] = {}
        for effect in ("constant", *FIELD_EFFECTS):
            group = {arm:[cells[effect][arm] for cells in models.values()] for arm in ARMS}
            scores = {}
            for arm in ARMS:
                values = group[arm]
                if any("score" not in r for r in (*values,*group[BASE])):
                    scores[arm] = dict(complete=False)
                    continue
                wins = [r["score"]-b["score"] for r,b in zip(values,group[BASE],strict=True)]
                scores[arm] = dict(complete=True, mean=fmean(r["score"] for r in values),
                    nominal=fmean(r["unit_score"] for r in values), delta_vs_base=fmean(wins),
                    paired_wins=sum(d>0 for d in wins), supports=fmean(wins)>0 and sum(d>0 for d in wins)>=4)
            summary[family][effect] = scores
    return dict(families=summary, generalizes=[arm for arm in (TWO,FOUR) if all(
        summary[family][effect][arm].get("supports") for family in FAMILIES for effect in FIELD_EFFECTS)])


def main(root, sources):
    root.mkdir(parents=True, exist_ok=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol = dict(metric=PROTOCOL, arms=list(ARMS), fit_seed=FIT_SEED, models=list(SEEDS),
            families=list(FAMILIES), new_effects=list(FIELD_EFFECTS),
            design="The positive teacher uses the neutral caption and transforms the frozen velocity. At every location add a common bias to channel zero, or add a fraction of channel one into channel zero. Match each effect's training-panel endpoint RMS to the ordinary broad caption change within 2.5 percent. The OFF scene, exposure, scheduler, training, evaluation and calibration match the caption study. The trial includes five model and scene seeds in each backbone family.",
            question="Does the scalar have a general advantage over the projection adapter, or did it benefit from targets that were generated by editing a caption?",
            gate="For each previously chosen scalar rate, require higher mean calibrated effect score than the shipped base and at least four of five paired model wins on each new operator in both families. Report all comparisons, nominal scores and the unchanged caption teacher separately. A pass applies to the measured synthetic operators.",
            source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"effect_trials.py",HERE/"test_field_teachers.py",HERE/"toy.py",HERE/"located_score.py")})
        if (root/"protocol.json").exists() and read(root/"protocol.json")!=protocol:
            raise ValueError("Registered field-teacher trial changed")
        save(root/"protocol.json",protocol)
        times = read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        for family in FAMILIES:
            for effect in ("constant", *FIELD_EFFECTS):
                run_fit(root/"pilot"/family/(effect+".json"),75131,effect,TWO,family,0,1)
        save(root/"pilot.json",pilot(root,sources,times))
        pending = Queue()
        for seed in SEEDS:
            for effect in FIELD_EFFECTS:
                for family in FAMILIES:
                    for arm in ARMS:
                        pending.put((seed,effect,family,arm))
        def work(gpu):
            while True:
                try:
                    seed,effect,family,arm = pending.get_nowait()
                except Empty:
                    return
                path = files(root/family,seed,effect,arm)
                run_fit(path,seed,effect,arm,family,gpu,448)
                checked(path,seed,effect,arm,family,times)
        with ThreadPoolExecutor(10) as pool:
            jobs = [pool.submit(work,gpu) for gpu in (0,1,1,0,1,1,0,1,1,1)]
            for job in jobs:
                job.result()
        rows = evidence(root,sources,times)
        save(root/"evidence.json",rows)
        save(root/"decision.json",summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("sources", type=Path)
    args = parser.parse_args()
    main(args.root,args.sources)

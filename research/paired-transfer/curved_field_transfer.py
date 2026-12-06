"""Test the current portable sliders on two nonlinear teacher velocity fields."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
from pathlib import Path
from queue import Empty, Queue
from statistics import fmean

from caption_field_choice import choose_against_caption
from caption_field_choice_screen import CHOICE, OLD, RECIPES
from caption_layout_transfer import ARMS, FAMILIES, check, files
from effect_trials import CURVED_FIELDS
from field_predictability_screen import LOCAL, TWO, assignment, audit_group, candidate, fit
from field_teacher_transfer import checked as linear_control, run_fit
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE, PRODUCT, read, save

SEEDS = (631121, 632247, 633353, 634489, 635533)


def inspect(path, seed, effect, role, family, times, steps=448):
    row = (candidate(path, seed, effect, role, times, steps, family=family) if role == LOCAL
           else check(path, seed, effect, role, family, times, steps))
    if "score" not in row:
        return row
    record = read(path)
    curve = record["curved_teacher"]
    if (curve["effect"] != effect or (curve["source_channel"], curve["destination_channel"]) != (1, 0)
            or curve["training_scenes"] != 16 or curve["neutral_timesteps"] != 10 or curve["neutral_values"] != 2560
            or curve["spread"] <= 0 or not math.isfinite(curve["center"]) or not 0 < curve["mean_square"] < 1
            or not .975 < record["train_norm"]["actual"] / record["train_norm"]["reference"] < 1.025):
        raise ValueError("Different response curve or unmatched training endpoint energy")
    return dict(row, curve=curve, normalization=record["train_norm"])


def check_pilots(root, sources, times):
    results = {}
    for family in FAMILIES:
        path = root/"pilot"/family/"field-shear.json"
        a = linear_control(path, 75131, "field-shear", TWO, family, times, 1)
        old = sources/"cycle-off-caption-field-teachers"/"pilot"/family/"field-shear.json"
        b = linear_control(old, 75131, "field-shear", TWO, family, times, 1)
        if any(a[k] != b[k] for k in ("raw", "score", "model", "teacher", "inputs", "data")):
            raise ValueError("Original linear shear pilot changed")
        curved = {e: inspect(root/"pilot"/family/(e+".json"), 75131, e, TWO, family, times, 1) for e in CURVED_FIELDS}
        receipts = [r["curve"] for r in curved.values()]
        if (any(receipts[0][k] != receipts[1][k] for k in ("center", "spread", "mean_square"))
                or any(r["data"] != a["data"] for r in curved.values())
                or len({r["teacher"] for r in [a, *curved.values()]}) != 3):
            raise ValueError("The three teacher mechanisms were not matched on neutral scenes and input scale")
        results[family] = dict(linear=a, curves=curved)
    return results


def evidence(root, assignments, times):
    groups = {}
    for family in FAMILIES:
        groups[family] = {}
        for seed in SEEDS:
            effects = {}
            for effect in CURVED_FIELDS:
                selection = assignments[family][str(seed)][effect]
                paths = {r: files(root/family, seed, effect, r) for r in RECIPES}
                rows = {r: inspect(p, seed, effect, r, family, times) for r, p in paths.items()}
                audit_group(rows, paths)
                measured = [v for v in rows.values() if "score" in v]
                if any(v["curve"] != measured[0]["curve"] or any(v[k] != selection[k]
                       for k in ("model", "inputs", "teacher")) for v in measured):
                    raise ValueError("The selector and the native fits saw different training inputs")
                effects[effect] = dict(arms=rows, selected=selection["role"], previous=selection["original_rule"]["role"])
            groups[family][str(seed)] = effects
    return groups


def summarize(groups):
    summary = {}
    for family, models in groups.items():
        output = {}
        for effect in CURVED_FIELDS:
            scores = {}
            for role in (*RECIPES, CHOICE, OLD):
                cells = {s: d[effect] for s, d in models.items()}
                rows = {s: c["arms"][c["selected"] if role == CHOICE else c["previous"] if role == OLD else role]
                        for s, c in cells.items()}
                if any("score" not in r for r in rows.values()):
                    scores[role] = dict(complete=False)
                    continue
                scores[role] = dict(complete=True, mean=fmean(r["score"] for r in rows.values()),
                      nominal=fmean(r["unit_score"] for r in rows.values()), models={s:r["score"] for s,r in rows.items()})
            contrast = None
            if all(r["complete"] for r in scores.values()):
                affine = scores[LOCAL]
                gap = affine["mean"] - scores[TWO]["mean"]
                wins = sum(v > scores[TWO]["models"][s] for s,v in affine["models"].items())
                contrast = dict(mean=gap, wins=wins, passes=gap >= 5 and wins >= 4 and affine["mean"] > scores[ARMS[0]]["mean"])
            output[effect] = dict(scores=scores, affine_over_2x=contrast)
        summary[family] = output
    return dict(families=summary, generalizes=all(v["affine_over_2x"] and v["affine_over_2x"]["passes"]
                                                   for row in summary.values() for v in row.values()))


def main(root, sources):
    root.mkdir(parents=True, exist_ok=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        files_to_record = ("curved_field_transfer.py", "test_curved_field_teachers.py", "effect_trials.py",
                           "field_predictability_screen.py", "field_predictability.py", "caption_field_choice.py", "toy.py")
        protocol = dict(metric=PROTOCOL, seeds=list(SEEDS), families=list(FAMILIES), tasks=list(CURVED_FIELDS), arms=list(RECIPES),
             design="Normalize neutral velocity channel one with its mean and population SD across the first sixteen neutral training trajectories. Add either tanh(2z) or tanh(2z) squared minus its training mean to channel zero. This applies the same function at every position. Freeze the measured moments for all panels. Match each training endpoint RMS to the clean caption task, use 448 stock updates, seed one, and keep both earlier training-only model-choice rules frozen.",
             primary="The affine head generalizes beyond linear shear on this panel if it beats fixed 2x by five calibrated points and on four of five independently seeded models per operator per family, and exceeds the shipped base mean in those four cells. Report both selector choices, all fixed recipes, and nominal results. These are toy velocity transformations; the two real Studio sliders retain their independent outcome.",
             source={str((HERE/p).relative_to(PRODUCT)):digest(HERE/p) for p in files_to_record})
        if (root/"protocol.json").exists() and read(root/"protocol.json") != protocol:
            raise ValueError("Registered study changed")
        save(root/"protocol.json", protocol)
        times = read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        with ThreadPoolExecutor(3) as pool:
            jobs = [pool.submit(run_fit, root/"pilot"/family/(e+".json"), 75131, e, TWO, family, gpu, 1)
                    for family in FAMILIES for e,gpu in zip(("field-shear", *CURVED_FIELDS), (0,1,1), strict=True)]
            for job in jobs:
                job.result()
        save(root/"pilot.json", check_pilots(root, sources, times))
        assignments = {}
        for family in FAMILIES:
            models = {}
            for seed in SEEDS:
                path = root/f"choices-{family}-{seed}.json"
                if not path.exists():
                    save(path, {e: assignment(seed, e, family, diagnostic=choose_against_caption) for e in CURVED_FIELDS})
                models[str(seed)] = read(path)
            assignments[family] = models
        receipt = root/"assignments.json"
        if receipt.exists() and read(receipt) != assignments:
            raise ValueError("Previous training-only decisions changed")
        save(receipt, assignments)
        work = Queue()
        for seed in SEEDS:
            for effect in CURVED_FIELDS:
                for family in FAMILIES:
                    for role in RECIPES:
                        work.put((seed, effect, family, role))
        def worker(gpu):
            while True:
                try:
                    seed, effect, family, role = work.get_nowait()
                except Empty:
                    return
                path = files(root/family, seed, effect, role)
                if role == LOCAL:
                    fit(path, seed, effect, role, gpu, 448, family=family)
                else:
                    run_fit(path, seed, effect, role, family, gpu, 448)
                inspect(path, seed, effect, role, family, times)
        with ThreadPoolExecutor(10) as pool:
            jobs = [pool.submit(worker, gpu) for gpu in (0,1,1,0,1,1,0,1,1,1)]
            for job in jobs:
                job.result()
        rows = evidence(root, assignments, times)
        save(root/"evidence.json", rows)
        save(root/"decision.json", summarize(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("sources", type=Path)
    a = p.parse_args()
    main(a.root, a.sources)

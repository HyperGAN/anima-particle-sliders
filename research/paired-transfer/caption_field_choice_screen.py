"""Test competing training-field explanations on previously unused seeded backbones."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import fcntl
import math
from pathlib import Path
from queue import Empty, Queue
from statistics import fmean

from caption_field_choice import choose_against_caption
from caption_layout_transfer import ARMS, FAMILIES, check, files
from effect_trials import MIXED_FIELDS
from field_predictability_screen import LOCAL, TWO, assignment, audit_group, candidate, fit
from field_teacher_transfer import checked as checked_field, run_fit
from located_score import PROTOCOL
from located_screen import digest
from mixed_field_transfer import verify as verify_mix
from reachability_screen import HERE, PRODUCT, read, save

SEEDS = (631121, 632247, 633353)
EFFECTS = ("constant", "caption-salient", "field-shear", *MIXED_FIELDS)
RECIPES = (*ARMS, LOCAL)
CHOICE = "competing explanations"
OLD = "absolute field threshold"


def inspect_fit(path, seed, effect, role, family, times):
    if effect in MIXED_FIELDS:
        return verify_mix(path, seed, effect, role, family, times, 448)
    if role == LOCAL:
        return candidate(path, seed, effect, LOCAL, times, 448, family=family)
    checker = checked_field if effect == "field-shear" else check
    return checker(path, seed, effect, role, family, times, 448)


def evidence(root, assignments, times):
    groups = {}
    for family in FAMILIES:
        models = {}
        for seed in SEEDS:
            effects = {}
            for effect in EFFECTS:
                cell = assignments[family][str(seed)][effect]
                paths = {a: files(root/family, seed, effect, a) for a in RECIPES}
                rows = {a: inspect_fit(p, seed, effect, a, family, times) for a, p in paths.items()}
                audit_group(rows, paths)
                for a, row in rows.items():
                    if "score" in row and any(row[k] != cell[k] for k in ("teacher", "inputs", "model")):
                        raise ValueError("The training-only diagnostic used different data from the native " + a + " fit")
                effects[effect] = dict(scores=rows, selected=cell["role"], previous=cell["original_rule"]["role"])
            models[str(seed)] = effects
        groups[family] = models
    return groups


def summarize(evidence):
    summary = {}
    for family, models in evidence.items():
        scores = {}
        for role in (*RECIPES, CHOICE, OLD):
            selected = {s: {e: c["scores"][c["selected"] if role == CHOICE else c["previous"] if role == OLD else role]
                            for e, c in cells.items()} for s, cells in models.items()}
            if any("score" not in v for cells in selected.values() for v in cells.values()):
                scores[role] = dict(complete=False)
                continue
            by_seed = {s: fmean(row["score"] for row in cells.values()) for s, cells in selected.items()}
            scores[role] = dict(complete=True, mean=fmean(by_seed.values()), by_seed=by_seed,
                                effects={e: fmean(c[e]["score"] for c in selected.values()) for e in EFFECTS},
                                nominal=fmean(r["unit_score"] for c in selected.values() for r in c.values()))
        wins = {}
        passes = False
        if all(row["complete"] for row in scores.values()):
            proposal = scores[CHOICE]
            for role in (TWO, LOCAL, OLD, ARMS[0], ARMS[2]):
                rival = scores[role]
                wins[role] = dict(gain=proposal["mean"] - rival["mean"], models=sum(
                    v > rival["by_seed"][s] for s, v in proposal["by_seed"].items()))
            passes = (all(wins[a]["gain"] > 0 and wins[a]["models"] >= 2 for a in (TWO, LOCAL, OLD))
                      and wins[ARMS[0]]["gain"] > 0 and proposal["nominal"] >= scores[OLD]["nominal"] - 1)
        summary[family] = dict(scores=scores, against=wins, passes=passes)
    return dict(families=summary, qualifies=all(r["passes"] for r in summary.values()))


def preflight():
    return {family: {effect: assignment(75131, effect, family, diagnostic=choose_against_caption)
                     for effect in ("constant", "field-shear")} for family in FAMILIES}


def main(root, sources):
    root.mkdir(parents=True, exist_ok=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source_files = ("caption_field_choice_screen.py", "caption_field_choice.py", "field_predictability_screen.py",
                        "field_predictability.py", "effect_trials.py", "toy.py", "test_caption_field_choice.py")
        protocol = dict(metric=PROTOCOL, model_seeds=SEEDS, backbones=FAMILIES, tasks=EFFECTS, arms=RECIPES,
             training="448 stock unified_v17 updates, Studio fit seed 1, 16 training scenes on ten-step trajectories.",
             decision="Estimate the shared neutral caption displacement via 64 central finite differences at plus and minus 0.25. Compare it with an affine map of the frozen neutral velocity on the same 64 cache rows from 16 scenes, using positions 2 and 7 on both trajectories. Fit ridge regression separately on each eight-scene fold, with relative ridge 0.0001. Select the trainable affine head if its held-out sum of squared errors is strictly smaller. All diagnostic coefficients are discarded. Preserve the previous training-only 50% rule as a comparator.",
             gate="Across the five effects with equal weight, require higher calibrated score and at least two of three model wins against each of fixed 2x, fixed affine, and the previous 50% rule in each family. Also require higher mean score than the shipped base and nominal score within one point of the old policy on both families. Report the fixed 4x rate and every individual task alongside the result.",
             source={str((HERE/p).relative_to(PRODUCT)): digest(HERE/p) for p in source_files})
        protocol = json.loads(json.dumps(protocol))
        if (root/"protocol.json").exists() and read(root/"protocol.json") != protocol:
            raise ValueError("The registered comparison changed")
        save(root/"protocol.json", protocol)
        if not (root/"preflight.json").exists():
            save(root/"preflight.json", preflight())
        pilot = read(root/"preflight.json")
        for family, value in pilot.items():
            if family not in FAMILIES or value["field-shear"]["role"] != LOCAL or value["constant"]["role"] != TWO:
                raise ValueError("Diagnostic pilot did not distinguish the two known mechanisms")
        if set(pilot) != set(FAMILIES):
            raise ValueError("Incomplete two-family pilot")
        choices = {}
        for family in FAMILIES:
            choices[family] = {}
            for seed in SEEDS:
                path = root/f"choices-{family}-{seed}.json"
                if not path.exists():
                    save(path, {e: assignment(seed, e, family, diagnostic=choose_against_caption) for e in EFFECTS})
                rows = read(path)
                if any(v["compared_rows"] != 64 or v["total_training_rows"] != 320 or
                       v["model"]["seed"] != seed or v["model"]["model"] != family or
                       any(not math.isfinite(x) for x in v["explained"].values()) for v in rows.values()):
                    raise ValueError("Wrong rows, frozen model or diagnostic scores")
                choices[family][str(seed)] = rows
        receipt = root/"assignments.json"
        if receipt.exists() and read(receipt) != choices:
            raise ValueError("Archived training-only selections changed")
        save(receipt, choices)
        times = read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        queue = Queue()
        for seed in SEEDS:
            for effect in EFFECTS:
                for family in FAMILIES:
                    for a in RECIPES:
                        queue.put((seed, effect, family, a))
        def work(gpu):
            while True:
                try:
                    seed, effect, family, role = queue.get_nowait()
                except Empty:
                    return
                path = files(root/family, seed, effect, role)
                if role == LOCAL:
                    fit(path, seed, effect, role, gpu, 448, family=family)
                else:
                    run_fit(path, seed, effect, role, family, gpu, 448)
                inspect_fit(path, seed, effect, role, family, times)
        with ThreadPoolExecutor(10) as pool:
            jobs = [pool.submit(work, gpu) for gpu in (0, 1, 1, 0, 1, 1, 0, 1, 1, 1)]
            for job in jobs:
                job.result()
        rows = evidence(root, choices, times)
        save(root/"evidence.json", rows)
        save(root/"decision.json", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("sources", type=Path)
    args = parser.parse_args()
    main(args.root, args.sources)

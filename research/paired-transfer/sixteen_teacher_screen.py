"""Measure the nominated scalar sliders at the sixteen-teacher scene count used by Studio."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from statistics import fmean
import sys

from generator_rate_screen import DEV, EFFECTS, FRESH, SCALAR_GAIN, matched, record
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE, PRODUCT, launch_fit, read, save
from toy import COSMOS


ARMS = ("baseline", "scalar-2x", "scalar-4x")
STAGES = {"development": DEV, "confirmation": FRESH}


def original(sources, stage, effect, arm, seed):
    if stage == "development":
        folder = "cycle-mask-free-noise" if arm == "baseline" else "cycle-scalar-rates/448"
    else:
        folder = "cycle-grid-free-finalists" if arm == "scalar-4x" else "cycle-scalar-rates/confirmation"
    return sources / folder / effect / arm / f"{seed}.json"


def cache_index(path):
    return read(path.with_suffix(".weights") / "raw.scoped.json")["cache_identity"]["index"]


def verify_pair(full_path, small_path, seed, effect, arm, steps=448):
    full, small = (record(p, seed, effect, arm, steps) for p in (full_path, small_path))
    if "score" not in small:
        row = read(small_path.with_suffix(".diverged.json"))
        if row["training_scenes"] != 16:
            raise ValueError("Divergence belongs to a different cohort")
    if "score" not in full or "score" not in small:
        return {"64": full, "16": small}
    original_index, selected_index = (cache_index(p) for p in (full_path, small_path))
    fit = read(small_path)
    selection = fit["training_selection"]
    if (len(original_index["shards"]) != 64 or selected_index["shards"] != original_index["shards"][:16]
            or selection != dict(source_cache=original_index["fingerprint"], source_scenes=64,
                                  exposed_scenes=16, exposed_rows=128, family_counts=[4]*4)
            or sum(s["count"] for s in selected_index["shards"]) != 128
            or full["teacher"] == small["teacher"]
            or full["model"] != dict(model=COSMOS, seed=seed, protocol="multi-effect-v1")
            or any(full[k] != small[k] for k in ("inputs", "model", "data", "generator_parameters", "critic_parameters"))):
        raise ValueError("The small fit did not get exactly the original first sixteen scene shards")
    if read(full_path)["train_norm"] != fit["train_norm"]:
        raise ValueError("The simulated teacher function changed")
    small["exposure"] = selection
    return {"64": full, "16": small}


def pilot(sources):
    archive = sources / "cycle-scalar-rates-pilot/rate-2.json"
    fresh = sources / "cycle-sixteen-teachers-pilot"
    a, b = (record(p, 75131, "constant", "scalar-2x", 1) for p in (archive, fresh / "64.json"))
    if any(a[k] != b[k] for k in ("raw", "score", "initial_state", "teacher", "inputs", "data")):
        raise ValueError("The unchanged original 64-teacher pilot failed exact replay")
    return verify_pair(archive, fresh / "16.json", 75131, "constant", "scalar-2x", 1)


def evidence(root, sources, stage):
    rows = {}
    for seed in STAGES[stage]:
        rows[str(seed)] = {}
        for effect in EFFECTS:
            cell = {}
            for arm in ARMS:
                small = root / stage / effect / arm / f"{seed}.json"
                cell[arm] = verify_pair(original(sources, stage, effect, arm, seed), small, seed, effect, arm)
            for size in ("64", "16"):
                matched({arm: cell[arm][size] for arm in ARMS})
            rows[str(seed)][effect] = cell
    return rows


def summarize(rows):
    out = {}
    for size in ("64", "16"):
        result = {}
        for arm in ARMS:
            cells = [c[arm][size] for effects in rows.values() for c in effects.values()]
            if any("score" not in c for c in cells):
                result[arm] = dict(complete=False)
                continue
            result[arm] = dict(complete=True, mean=fmean(c["score"] for c in cells),
                               nominal=fmean(c["unit_score"] for c in cells),
                               effects={e:fmean(v[e][arm][size]["score"] for v in rows.values()) for e in EFFECTS},
                               by_seed={s:fmean(c[arm][size]["score"] for c in effects.values()) for s,effects in rows.items()})
        for arm in ARMS[1:]:
            if result[arm]["complete"] and result["baseline"]["complete"]:
                differences = {s:v-result["baseline"]["by_seed"][s] for s,v in result[arm]["by_seed"].items()}
                result[arm]["versus_base"] = dict(by_seed=differences, wins=sum(d>0 for d in differences.values()), mean=fmean(differences.values()))
        out[size] = result
    return out


def main(root, sources):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rule = dict(metric=PROTOCOL, frozen=COSMOS, development=list(DEV), confirmation=list(FRESH), arms=list(ARMS),
                    question="Does the scalar's lead over the paired base survive when the trainer can draw from only 16 distinct teacher scenes?",
                    exposure="Keep the original frozen teacher function and evaluation panel. Expose only the first 16 of the original 64 immutable training shards, four per neutral scene family. Each toy scene contributes eight native fields. Both sizes train for 448 updates at batch two. The scalar's physical noise is estimated only from its exposed shards.",
                    rule="On the five confirmation backbones, support each scalar versus base at 16 teachers only with a positive mean difference and at least four wins. Report 16 versus 64 scores, nominal dials and each effect. All architecture comparisons are within a matched training size. This tests scene count on a toy and cannot substitute for Studio images.",
                    source={p.name:digest(p) for p in (Path(__file__), HERE / "teacher_subset.py", HERE / "effect_trials.py",
                            HERE / "located_archive.py", HERE / "toy.py", HERE / "generator_rate_screen.py", PRODUCT / "lumen_studio_scoped/training.py")})
        spec = root / "protocol.json"
        if spec.exists() and read(spec) != rule:
            raise ValueError("The sixteen-teacher protocol changed")
        save(spec, rule)
        save(root / "pilot.json", pilot(sources))
        def fit(job, gpu):
            stage, seed, effect, arm = job
            path = root / stage / effect / arm / f"{seed}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_file() or path.with_suffix(".diverged.json").is_file():
                return
            args = [sys.executable, "-u", str(HERE / "effect_trials.py"), "--recipe", "baseline" if arm=="baseline" else SCALAR_GAIN,
                    "--seed", str(seed), "--effect", effect, "--steps", "448", "--extended", "--located", "--training-scenes", "16", "--output", str(path)]
            if arm != "baseline":
                args += ["--generator-rate-factor", str(2 if arm=="scalar-2x" else 4)]
            with path.with_suffix(".log").open("a") as log:
                launch_fit(args, gpu, dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), log)
        futures = []
        with ThreadPoolExecutor(3) as zero, ThreadPoolExecutor(7) as one:
            for stage, seeds in STAGES.items():
                for i, seed in enumerate(seeds):
                    for j, effect in enumerate(EFFECTS):
                        gpu = 0 if (3*i+j)%4==0 else 1
                        for arm in ARMS:
                            futures.append((zero,one)[gpu].submit(fit, (stage,seed,effect,arm), gpu))
            for future in futures:
                future.result()
        rows = {stage:evidence(root, sources, stage) for stage in STAGES}
        summary = {stage:summarize(v) for stage,v in rows.items()}
        confirm = summary["confirmation"]["16"]
        supported = [a for a in ARMS[1:] if (d:=confirm[a].get("versus_base")) and d["mean"]>0 and d["wins"]>=4]
        save(root / "evidence.json", rows)
        save(root / "decision.json", dict(stages=summary,supported=supported))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path)
    args = parser.parse_args()
    main(args.output, args.sources)

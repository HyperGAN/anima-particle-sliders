"""Cross the two native generators and critics at identical measured training noise."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean
import sys
import time

from effect_trials import CROSSED, EFFECTS, FIELD_RESIDUALS, SCALAR_GAIN, WEIGHTED_SCALARS
from located_score import PROTOCOL
from located_screen import digest
from mask_free_noise_screen import DEV
from reachability_screen import HERE, PRODUCT, launch_fit, read, save

PROJECTION, FULL = "qkvo-native-noise", "units-noise-only"
PORTABLE, CAPTION = CROSSED
CELLS = (PROJECTION, FULL, PORTABLE, CAPTION)
CONTROLS = (PROJECTION, FULL, "baseline")
FRESH = (77137, 77317, 77527, 77711, 77933)
CRITIC = {"cycle28-neutral-even":"paired-form-mlp","cycle28-neutral-odd":"paired-form-mlp",**{name:"per-site-quadratic" for name in (*WEIGHTED_SCALARS,*FIELD_RESIDUALS)}, SCALAR_GAIN: "per-site-quadratic", PROJECTION: "paired-form-mlp", FULL: "per-site-quadratic", PORTABLE: "per-site-quadratic",
          CAPTION: "paired-form-mlp", "baseline": "paired-form-mlp"}


def receipt(path, seed, effect, arm, steps=448, *, generator_rate_factor=1, fit_seed=None):
    training_seed = seed if fit_seed is None else fit_seed
    failed = path.with_suffix(".diverged.json")
    if failed.is_file():
        if path.exists():
            raise ValueError(f"Fit has both a divergence and a result: {path}")
        row = read(failed)
        if row.get("fit_seed", seed) != training_seed:
            raise ValueError("Divergence belongs to a different training seed")
        if (row["seed"], row["effect"], row["recipe"], row.get("generator_rate_factor", 1)) != (seed, effect, arm, generator_rate_factor):
            raise ValueError("Divergence belongs to a different fit")
        return dict(diverged=True, reason=row["reason"], sha256=digest(failed))
    row = read(path)
    bundle = path.with_suffix(".weights")
    scoped = read(bundle / "raw.scoped.json")
    opt = scoped["options"]
    if (row["seed"], row["effect"], row["recipe"], row["protocol"], row["training_method"], row["steps"],
            row["geometry"]["critic"]) != (seed, effect, arm, PROTOCOL, "stock-unified_v17", steps, CRITIC[arm]):
        raise ValueError(f"Wrong fit or critic: {path}")
    if row.get("fit_seed", seed) != training_seed:
        raise ValueError("The reported training seed differs")
    if not math.isfinite(row["score"]) or row != read(bundle / "result.json"):
        raise ValueError("Published score differs from the fit archive")
    for name, sha in row["archive"].items():
        if digest(bundle / name) != sha:
            raise ValueError(f"Archived artifact changed: {name}")
    if (opt["seed"], opt["total_steps"], opt["batch_size"], opt["preset"], opt["response_scale"], opt["ema_decay"],
            opt["learning_rates"]) != (training_seed, 1024, 2, "unified_v17", 1., None,
                                      {"lr": .00075*generator_rate_factor, "d_lr_mult": 12./generator_rate_factor,
                                       "prior_lr_mult": 40./generator_rate_factor}):
        raise ValueError("Training options differ")
    if row.get("generator_rate_factor",1) != generator_rate_factor:
        raise ValueError("Recorded generator rate differs")
    if "observed_initial_rates" in row or generator_rate_factor != 1:
        expected = dict(g=.00075*generator_rate_factor, d=.009, particle=.03)
        actual = row["observed_initial_rates"]
        if actual.keys() != expected.keys() or any(not math.isclose(actual[k], v, rel_tol=1e-12) for k,v in expected.items()):
            raise ValueError("Native optimizer rates differ")
    if opt["sigma"] != row["actual_sigma"] or scoped["completed_steps"] != steps:
        raise ValueError("Noise or update receipt differs")
    if scoped["native_RAW_sha256"] != row["archive"]["raw.safetensors"]:
        raise ValueError("Native export points to different weights")
    policies = scoped["initialization"]["parameter_policies"]
    def parameter_hash(component):
        values = sorted((p["name"], p["after_sha256"]) for p in policies if p["name"].startswith(component + "."))
        if not values:
            raise ValueError("No parameters recorded for " + component)
        return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()
    return dict(score=row["score"], sigma=row["actual_sigma"], data=row["data_sha256"],
                model=scoped["model_identity"], teacher=scoped["cache_identity"]["index"]["fingerprint"],
                inputs=scoped["cache_identity"]["index"]["input_fingerprint"],
                generator_parameters=parameter_hash("adapter"), critic_parameters=parameter_hash("critic"),
                initial_state=row.get("factor_initial"), raw=scoped["native_RAW_sha256"], receipt=digest(path))


def summarize(rows, arms=(*CELLS, "baseline")):
    seeds = list(rows)
    means = {}
    for arm in arms:
        scores = [r[arm]["score"] for seed in seeds for r in rows[seed].values() if "score" in r[arm]]
        means[arm] = fmean(scores) if len(scores) == len(seeds) * len(EFFECTS) else None
    by_seed = {}
    for seed, effects in rows.items():
        by_seed[seed] = {arm: fmean(v[arm]["score"] for v in effects.values())
                         if all("score" in v[arm] for v in effects.values()) else None for arm in means}
    return dict(means=means, by_seed=by_seed)


def check_pair(rows):
    ok = {arm: row for arm, row in rows.items() if "score" in row}
    if len({(r["data"],r["teacher"],r["inputs"],json.dumps(r["model"],sort_keys=True)) for r in ok.values()}) > 1:
        raise ValueError("Model or target arrays differ")
    if len({row["sigma"] for arm, row in ok.items() if arm in (*CELLS, SCALAR_GAIN)}) > 1:
        raise ValueError("Factorial cells used different noise levels")
    for first, second, component in ((PORTABLE, PROJECTION, "generator"), (CAPTION, FULL, "generator"),
                                     (PORTABLE, FULL, "critic"), (CAPTION, PROJECTION, "critic")):
        if first not in ok or second not in ok:
            continue
        a, b = ok[first], ok[second]
        if a[component + "_parameters"] != b[component + "_parameters"]:
            raise ValueError(f"Initial {component} parameters differ for {first} and {second}")
        if a["initial_state"] and b["initial_state"] and a["initial_state"][component] != b["initial_state"][component]:
            raise ValueError(f"Initial {component} buffers differ for {first} and {second}")


def phase(folder, seeds, sources, *, arms=(*CELLS, "baseline"), workers=4, steps=448, fit_args=()):
    def path_for(seed, effect, arm):
        return sources.get(arm, folder) / effect / arm / f"{seed}.json"
    jobs = [(s, e, a) for s in seeds for e in EFFECTS for a in arms if a not in sources]
    def fit(job):
        seed, effect, arm = job
        path = path_for(seed, effect, arm)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() and not path.with_suffix(".diverged.json").exists():
            gpu = (seeds.index(seed) + EFFECTS.index(effect) + arms.index(arm)) % 2
            args = [sys.executable, "-u", str(HERE / "effect_trials.py"), "--seed", str(seed), "--effect", effect,
                    "--recipe", arm, "--steps", str(steps), "--located", "--extended", "--output", str(path), *fit_args]
            with path.with_suffix(".log").open("a") as log:
                launch_fit(args, gpu, dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), log)
        return receipt(path, seed, effect, arm, steps)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fit, jobs))
    result = {}
    for seed in seeds:
        result[str(seed)] = {}
        for effect in EFFECTS:
            cells = {}
            for arm in arms:
                path = path_for(seed, effect, arm)
                while not (path.exists() or path.with_suffix(".diverged.json").exists()):
                    time.sleep(30)
                cells[arm] = receipt(path, seed, effect, arm, steps)
            check_pair(cells)
            result[str(seed)][effect] = cells
    return result


def clears(summary, arm, required_wins):
    score = summary["means"][arm]
    return score is not None and all(summary["means"][c] is not None and score > summary["means"][c] and
            sum(row[arm] > row[c] for row in summary["by_seed"].values()) >= required_wins for c in CONTROLS)


def main(out, ordinary, full, preflight):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pilot = {arm:receipt(preflight / (arm + ".json"),75131,"constant",arm,steps=1) for arm in CELLS}
        check_pair(pilot)
        if not all(row.get("initial_state") is not None and
                   row["initial_state"]["spatial_mask"] == (arm in (FULL,CAPTION)) for arm,row in pilot.items()):
            raise ValueError("Expected native one-update receipts for the two mask-free and two masked cells")
        spec = dict(metric=PROTOCOL, cells=CELLS, control="baseline", development=DEV, fresh=FRESH,
                    preflight=pilot, updates=448,
                    rule="Advance a crossed cell that beats each diagonal and the product base in mean score and on 2/3 development backbones. Select by mean, breaking a tie in favor of the projection adapter. Qualify at 95 mean and 4/5 paired wins against each control on fresh backbones.",
                    source={str(p.relative_to(PRODUCT)): digest(p) for p in
                            (Path(__file__), HERE / "effect_trials.py", HERE / "located_score.py",
                             PRODUCT / "lumen_studio_scoped/training.py")})
        spec = json.loads(json.dumps(spec))
        if (out / "protocol.json").exists() and read(out / "protocol.json") != spec:
            raise ValueError("Registered experiment changed")
        save(out / "protocol.json", spec)
        if (out / "decision.json").is_file():
            return
        dev = phase(out, DEV, {PROJECTION: ordinary, "baseline": ordinary, FULL: full})
        screen = summarize(dev)
        eligible = [arm for arm in CROSSED if clears(screen, arm, 2)]
        result = dict(screen=screen, eligible=eligible, solved=False, promoted=None)
        save(out / "development-evidence.json", dev)
        save(out / "screen.json", result)
        if eligible:
            chosen = max(eligible, key=lambda arm: screen["means"][arm])
            fresh = phase(out / "confirmation", FRESH, {})
            summary = summarize(fresh)
            result.update(chosen=chosen, confirmation=summary,
                          solved=summary["means"][chosen] is not None and summary["means"][chosen] >= 95 and clears(summary, chosen, 4))
            if result["solved"]:
                result["promoted"] = chosen
            save(out / "confirmation-evidence.json", fresh)
        save(out / "decision.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "ordinary", "full", "preflight"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.out.resolve(), args.ordinary.resolve(), args.full.resolve(), args.preflight.resolve())

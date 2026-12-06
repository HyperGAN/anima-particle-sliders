"""Vary only native fit randomness on two fixed backbone and teacher panels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from statistics import fmean
import sys

from generator_rate_screen import EFFECTS, SCALAR_GAIN, matched, record
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE, PRODUCT, launch_fit, read, save
from toy import COSMOS, UNET


MODELS = {COSMOS: (87107, "cycle-scalar-rates/confirmation"), UNET: (91129, "cycle-unet-rate-confirmation")}
NEW_SEEDS = (1, 17)
ARMS = ("baseline", "scalar-2x")


def verify_pilot(sources):
    path = sources / "cycle-scalar-rates-pilot/rate-2.json"
    original = record(path, 75131, "constant", "scalar-2x", 1)
    pilot = {}
    for seed in (75131, 1):
        path = sources / "cycle-fixed-teachers-seed-pilot" / f"{seed}.json"
        row = record(path, 75131, "constant", "scalar-2x", 1, fit_seed=seed)
        unchanged_inputs(original, row)
        if seed == 75131 and any(row[k] != original[k] for k in ("score", "raw", "initial_state")):
            raise ValueError("Passing the original training seed explicitly changed the fit")
        if seed == 1 and (row["raw"] == original["raw"] or row["critic_parameters"] == original["critic_parameters"]):
            raise ValueError("The alternate training seed did not change the fit")
        pilot[str(seed)] = row
    return pilot


def unchanged_inputs(original, repeat):
    if any(v.get("diverged") for v in (original, repeat)):
        return
    if any(original[key] != repeat[key] for key in ("data", "model", "teacher", "inputs", "sigma")):
        raise ValueError("Changing the fit seed altered the fixed model, dataset, teacher or noise level")


def fit_path(root, sources, model, fit_seed, effect, arm):
    model_seed, archive = MODELS[model]
    if fit_seed == model_seed:
        return sources / archive / effect / arm / f"{model_seed}.json"
    return root / model / str(fit_seed) / effect / arm / f"{model_seed}.json"


def measure(root, sources):
    evidence, decisions = {}, {}
    for model, (model_seed, _) in MODELS.items():
        repeats = {}
        summary = {}
        for seed in (model_seed, *NEW_SEEDS):
            cells = {}
            for effect in EFFECTS:
                cell = {}
                for arm in ARMS:
                    path = fit_path(root, sources, model, seed, effect, arm)
                    row = record(path, model_seed, effect, arm, 448, fit_seed=seed)
                    if "score" in row and row["model"] != dict(model=model, seed=model_seed, protocol="multi-effect-v1"):
                        raise ValueError("Unexpected frozen toy model")
                    if seed != model_seed:
                        unchanged_inputs(repeats[str(model_seed)][effect][arm], row)
                    cell[arm] = row
                matched(cell)
                cells[effect] = cell
            repeats[str(seed)] = cells
            if any("score" not in cell[a] for cell in cells.values() for a in ARMS):
                summary[str(seed)] = dict(complete=False)
                continue
            scores = {a: fmean(cell[a]["score"] for cell in cells.values()) for a in ARMS}
            nominal = {a: fmean(cell[a]["unit_score"] for cell in cells.values()) for a in ARMS}
            summary[str(seed)] = dict(complete=True, scores=scores, unit=nominal,
                                      gain=scores["scalar-2x"] - scores["baseline"])
        complete = all(r["complete"] for r in summary.values())
        evidence[model] = repeats
        decisions[model] = dict(repeats=summary, complete=complete,
                                always_higher=complete and all(r["gain"] > 0 for r in summary.values()))
    return evidence, decisions


def main(root, sources, workers):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "screen.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = dict(metric=PROTOCOL, models={k:v[0] for k,v in MODELS.items()}, arms=list(ARMS),
                    additional_fit_seeds=list(NEW_SEEDS), effects=list(EFFECTS), steps=448,
                    primary="On each first confirmation backbone, report whether the selected grid-free 2× exceeds the shipped base at all three native fit seeds averaged across three effects. Treat a missing or diverged fit as incomplete.",
                    scope="The original fits were previously measured. Repeats use the Studio seed 1 and the fixed seed 17. Frozen model weights, training scenes, teacher responses, calibration and held-out inputs stay fixed. The native seed affects initialization, sample order and engine noise together.",
                    source={p.name:digest(p) for p in (Path(__file__), HERE / "effect_trials.py", HERE / "located_archive.py",
                            HERE / "portable_critic_screen.py", HERE / "generator_rate_screen.py", PRODUCT / "lumen_studio_scoped/training.py")})
        registration = root / "protocol.json"
        if registration.is_file() and read(registration) != spec:
            raise ValueError("Training-seed registration differs")
        save(registration, spec)
        save(root / "pilot.json", verify_pilot(sources))
        def fit(job):
            model, seed, effect, arm = job
            path = fit_path(root, sources, model, seed, effect, arm)
            if path.is_file() or path.with_suffix(".diverged.json").is_file():
                return
            model_seed, _ = MODELS[model]
            path.parent.mkdir(exist_ok=True, parents=True)
            command = [sys.executable, "-u", str(HERE / "effect_trials.py"), "--backbone", model,
                       "--recipe", SCALAR_GAIN if arm == "scalar-2x" else "baseline", "--seed", str(model_seed),
                       "--fit-seed", str(seed), "--effect", effect, "--steps", "448", "--extended", "--located",
                       "--output", str(path)]
            if arm == "scalar-2x":
                command += ["--generator-rate-factor", "2"]
            with path.with_suffix(".log").open("a") as log:
                launch_fit(command, 1, dict(os.environ, CUDA_VISIBLE_DEVICES="1"), log)
        jobs = [(model, seed, effect, arm) for seed in NEW_SEEDS for effect in EFFECTS for model in MODELS for arm in ARMS]
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(fit, jobs))
        evidence, decision = measure(root, sources)
        save(root / "evidence.json", evidence)
        save(root / "decision.json", decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    main(args.output, args.sources, args.workers)

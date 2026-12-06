"""Compare half teacher-edit noise with the normalized scalar's stock noise on frozen U-Nets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import sys

from scalar_noise_screen import DEV, EFFECTS, SCALAR_GAIN, assess, audit, matched, passes
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE, PRODUCT, launch_fit, read, save
from unet_rate_confirmation import SEEDS, UNET


STAGES = {"development": (DEV, "cycle-unet-rates"), "confirmation": (SEEDS, "cycle-unet-rate-confirmation")}


def checked(path, seed, effect, arm, steps=448):
    row = audit(path, seed, effect, arm, steps)
    report = read(path if "score" in row else path.with_suffix(".diverged.json"))
    if report.get("backbone") != UNET or ("score" in row and row["model"] != dict(model=UNET, seed=seed, protocol="multi-effect-v1")):
        raise ValueError("Wrong U-Net backbone")
    return row


def check_pilot(sources):
    root = sources / "cycle-unet-relative-noise-pilot"
    reference = checked(sources / "cycle-unet-rate-preflight/rate-2.json", 75131, "constant", "stock", 1)
    pair = {arm:checked(root / (arm + ".json"), 75131, "constant", arm, 1) for arm in ("stock", "half")}
    matched(pair)
    if any(pair["stock"][key] != reference[key] for key in ("raw", "score", "sigma", "initial_state", "data", "teacher", "inputs")):
        raise ValueError("The exact stock U-Net pilot did not reproduce")
    return pair


def evidence(root, sources, stage):
    seeds, controls = STAGES[stage]
    rows = {}
    for seed in seeds:
        rows[str(seed)] = {}
        for effect in EFFECTS:
            cell = dict(stock=checked(sources / controls / effect / "scalar-2x" / f"{seed}.json", seed, effect, "stock"),
                        half=checked(root / stage / effect / f"{seed}.json", seed, effect, "half"))
            matched(cell)
            rows[str(seed)][effect] = cell
    return rows


def main(root, sources, workers):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cosmos_file = sources / "cycle-scalar-relative-noise/development-scores.json"
        if not passes(read(cosmos_file)["half"], 2):
            raise ValueError("Half noise did not clear the three-backbone Cosmos screen")
        spec = dict(metric=PROTOCOL, backbone=UNET, dev=list(DEV), fresh=list(SEEDS), factor=.5,
                    control="One training-edit RMS, single global gain, 2× generator rate, normalized quadratic critic.",
                    rule="Fit all eight backbones. On the five confirmation backbones require at least one calibrated point over stock, four wins and no more than one point of nominal loss. Preserve all three effect families and any divergences.",
                    scope="The new half-noise U-Net fits follow the Cosmos development result. The nine-backbone Cosmos confirmation and the registered Studio comparisons remain separate.",
                    cosmos_development_sha256=digest(cosmos_file),
                    source={p.name:digest(p) for p in (Path(__file__), HERE / "effect_trials.py", HERE / "scalar_noise_screen.py",
                            HERE / "located_archive.py", HERE / "unet_rate_confirmation.py", PRODUCT / "lumen_studio_scoped/training.py")})
        prior = root / "protocol.json"
        if prior.exists() and read(prior) != spec:
            raise ValueError("The U-Net noise protocol changed")
        save(prior, spec)
        save(root / "pilot.json", check_pilot(sources))
        def fit(job):
            stage, seed, effect = job
            path = root / stage / effect / f"{seed}.json"
            path.parent.mkdir(exist_ok=True, parents=True)
            if path.exists() or path.with_suffix(".diverged.json").exists():
                return
            command = [sys.executable, "-u", str(HERE / "effect_trials.py"), "--backbone", UNET,
                       "--recipe", SCALAR_GAIN, "--seed", str(seed), "--effect", effect, "--steps", "448", "--located",
                       "--extended", "--generator-rate-factor", "2", "--noise-factor", ".5", "--output", str(path)]
            with path.with_suffix(".log").open("a") as log:
                launch_fit(command, 1, dict(os.environ, CUDA_VISIBLE_DEVICES="1"), log)
        jobs = [(stage, seed, effect) for stage, (seeds, _) in STAGES.items() for seed in seeds for effect in EFFECTS]
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(fit, jobs))
        rows = {stage:evidence(root, sources, stage) for stage in STAGES}
        reports = {stage:assess(stage_rows, "half") for stage, stage_rows in rows.items()}
        save(root / "evidence.json", rows)
        save(root / "decision.json", dict(stages=reports, qualified=passes(reports["confirmation"], 4)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    main(args.output, args.sources, args.workers)

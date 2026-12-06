"""Compare the shipped paired architecture and scalar caption architecture at matched rates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import sys

from generator_rate_screen import DEV, EFFECTS, FRESH, record
from located_score import PROTOCOL
from located_screen import digest
from portable_critic_screen import check_pair, receipt, summarize
from reachability_screen import HERE, launch_fit, read, save


def fit_base(study, effect, seed, factor, gpu):
    path = study / effect / f"base-{factor}x" / f"{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() and not path.with_suffix(".diverged.json").is_file():
        args = [sys.executable, "-u", str(HERE / "effect_trials.py"), "--recipe", "baseline",
                "--effect", effect, "--seed", str(seed), "--steps", "448", "--located", "--extended",
                "--generator-rate-factor", str(factor), "--output", str(path)]
        with path.with_suffix(".log").open("a") as log:
            launch_fit(args, gpu, dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), log)
    return receipt(path, seed, effect, "baseline", generator_rate_factor=factor)


def phase(root, sources, seeds, factors, *, fresh):
    stage = "confirmation" if fresh else "development"
    scalar_dir = sources / "cycle-scalar-rates" / ("confirmation" if fresh else "448")
    base_dir = scalar_dir if fresh else sources / "cycle-mask-free-noise"
    tasks = [(effect, seed, factor, (i + j + k) % 2)
             for i, seed in enumerate(seeds) for j, effect in enumerate(EFFECTS)
             for k, factor in enumerate(factors)]
    def train(task):
        return fit_base(root / stage, *task)
    with ThreadPoolExecutor(2) as pool:
        fits = list(pool.map(train, tasks))
    rows = {str(seed): {effect: {} for effect in EFFECTS} for seed in seeds}
    for (effect, seed, factor, _), fit in zip(tasks, fits):
        cell = rows[str(seed)][effect]
        filename = f"{seed}.json"
        if "base-1x" not in cell:
            cell["base-1x"] = receipt(base_dir / effect / "baseline" / filename, seed, effect, "baseline")
        label = f"scalar-{factor}x"
        parent = sources / "cycle-grid-free-finalists" if fresh and factor == 4 else scalar_dir
        cell[label] = record(parent / effect / label / filename, seed, effect, label, 448)
        cell[f"base-{factor}x"] = fit
        check_pair(cell)
        reference = cell["base-1x"]
        if "score" in fit and "score" in reference:
            for key in ("generator_parameters", "critic_parameters", "sigma"):
                if reference[key] != fit[key]:
                    raise ValueError(f"Incumbent initialization or noise changed for {key}")
    arms = ("base-1x", *(f"{architecture}-{f}x" for f in factors for architecture in ("base", "scalar")))
    scores = summarize(rows, arms)
    save(root / f"{stage}-evidence.json", rows)
    save(root / f"{stage}-scores.json", scores)
    return scores


def study(root, sources):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = dict(metric=PROTOCOL, development=list(DEV), confirmation=list(FRESH),
                        effects=list(EFFECTS), tuned_base_factors=[2, 4], updates=448, batch=2, horizon=1024,
                        comparison="Shipped paired critic and projection generator, including sigma 0.15. "
                                   "Only G changes. D stays at 0.009 and the particle prior stays at 0.03. "
                                   "Compare with the shipped base and verified scalar fits at each matched rate.",
                        selection="Advance the highest mean incumbent rate that beats the shipped base in mean and on at least two of three development backbones. "
                                  "Confirm that rate on the five previously measured scalar backbones. Compare it to the scalar at that same rate. "
                                  "A directional confirmation requires a higher mean and four of five paired backbone wins. Retain every divergence.",
                        source={file: digest(HERE / file) for file in
                                ("incumbent_rate_control.py", "effect_trials.py", "portable_critic_screen.py", "located_score.py")})
        path = root / "protocol.json"
        if path.exists() and read(path) != protocol:
            raise ValueError("Registered base control changed")
        save(path, protocol)
        dev = phase(root, sources, DEV, (2, 4), fresh=False)
        def better(scores, first, second, required):
            means = scores["means"]
            return (means[first] is not None and means[second] is not None and means[first] > means[second]
                    and sum(row[first] > row[second] for row in scores["by_seed"].values()) >= required)
        eligible = [f for f in (2, 4) if better(dev, f"base-{f}x", "base-1x", 2)]
        report = dict(development=dev, confirmation=None, advanced=None)
        if eligible:
            factor = max(eligible, key=lambda f: dev["means"][f"base-{f}x"])
            # Confirmation reuses the exact original 1x and scalar controls.
            confirmation = phase(root, sources, FRESH, (factor,), fresh=True)
            base, scalar = f"base-{factor}x", f"scalar-{factor}x"
            report.update(advanced=factor, confirmation=confirmation,
                          matched_preference=next((a for a, b in ((base, scalar), (scalar, base))
                                                   if better(confirmation, a, b, 4)), None))
        save(root / "decision.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path)
    args = parser.parse_args()
    study(args.output, args.sources)

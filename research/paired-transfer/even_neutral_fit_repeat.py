"""Run the pre-registered, source-matched optimizer-seed replication."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import fmean
import sys
import time

from even_neutral_results import contrast, verify
from even_neutral_study import EVEN, ODD, MAG, SEEDS, FAMILIES, path_for

HERE = Path(__file__).resolve().parent
ROWS = [(seed, family, MAG, arm, 448) for seed in SEEDS for family in FAMILIES for arm in (EVEN, ODD)]
METRICS = ("score", "nominal", "half_transition", "full_transition", "half_integrity", "full_integrity")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def summarize(root, original):
    observations, decisions = {}, {}
    for family in FAMILIES:
        current, previous = [], []
        for seed in SEEDS:
            new, old = {}, {}
            for arm in (EVEN, ODD):
                row = (seed, family, MAG, arm, 448)
                new[arm] = verify(path_for(root, row), row, fit_seed=2)
                old[arm] = verify(path_for(original, row), row, fit_seed=1)
                if "score" in new[arm]:
                    for key in ("data", "teacher", "inputs", "model", "sigma"):
                        if new[arm][key] != old[arm][key]:
                            raise ValueError(f"Repeat changed {key} for {row}")
                observations[f"{seed}/{family}/{arm}"] = new[arm]
            if all("score" in item for item in new.values()):
                for key in ("data", "teacher", "inputs", "model", "critic", "common_init", "sigma"):
                    if new[EVEN][key] != new[ODD][key]:
                        raise ValueError(f"Arms differ on {key} for {seed}, {family}")
            current.append(new)
            previous.append(old)
        complete = all("score" in arm for pair in current for arm in pair.values())
        first = contrast(previous, ODD, "score")
        decisions[family] = dict(complete=complete, original_seed1_primary=first, passed=False)
        if complete:
            measured = {metric: contrast(current, ODD, metric) for metric in METRICS}
            primary = measured["score"]
            means = {arm: {metric: fmean(pair[arm][metric] for pair in current) for metric in METRICS}
                     for arm in (EVEN, ODD)}
            decisions[family].update(means=means, paired=measured,
                                     passed=primary["mean"] >= 5 and primary["wins"] == len(SEEDS))
    save(root / "evidence.json", observations)
    save(root / "decision.json", decisions)


def run(root, original, coordinator, reservation):
    sys.path.insert(0, str(coordinator))
    from balanced_toy_admission import dispatch
    from guard_local_study import command_line, existing_workers
    root.mkdir(exist_ok=True, parents=True)
    sources = [HERE / name for name in ("effect_trials.py", "EVEN_NEUTRAL_FIT2.md", "even_neutral_results.py",
               "even_neutral_study.py", "even_neutral_fit_repeat.py", "portable_critic_screen.py")]
    sources.append(HERE.parents[1] / "lumen_studio/shared_displacement.py")
    registered = {p.name: digest(p) for p in sources}
    prior = json.loads((original / "registered-source.json").read_text())
    for key in ("effect_trials.py", "even_neutral_study.py", "shared_displacement.py"):
        if registered[key] != prior[key]:
            raise ValueError("Fit source differs from the original trial: " + key)
    spec = root / "registered-source.json"
    if spec.exists() and json.loads(spec.read_text()) != registered:
        raise ValueError("Local source no longer matches frozen registration")
    save(spec, registered)
    adopted = existing_workers(root)

    def fit(entry):
        index, row = entry
        seed, family, effect, arm, steps = row
        path = path_for(root, row)
        path.parent.mkdir(exist_ok=True, parents=True)
        if path in adopted:
            pid, argv = adopted[path]
            while command_line(pid) == argv:
                time.sleep(2)
        if path.exists() or path.with_suffix(".diverged.json").exists():
            return
        command = [sys.executable, "-u", str(HERE / "effect_trials.py"), "--backbone", family, "--seed",
                   str(seed), "--fit-seed", "2", "--effect", effect, "--recipe", arm, "--steps", str(steps),
                   "--generator-rate-factor", "2", "--training-scenes", "16", "--trajectory-schedule",
                   "studio10", "--extended", "--located", "--output", str(path)]
        with path.with_suffix(".log").open("a") as log:
            dispatch(command, index % 2, os.environ.copy(), log, reservation, root.parent / "gpu-admissions.jsonl")
    with (root / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(fit, enumerate(ROWS)))
        summarize(root, original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("root", "original", "coordinator", "reservation"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    run(args.root, args.original, args.coordinator, args.reservation)

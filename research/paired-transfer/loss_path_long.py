"""Gate GPU measurements on exact native-fit parity and the 64-step critic signal."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch
from safetensors.torch import load_file

from loss_path_screen import ARMS, SEED, TICKS, fit, read, sha
from reachability_screen import launch_fit
from toy import atomic_json

HERE = Path(__file__).resolve().parent


def run_pair(root, arm, steps):
    directory = root / f"steps-{steps}" / arm
    directory.mkdir(parents=True, exist_ok=True)
    observed = fit(directory / "observed.json", arm, steps, TICKS, "cuda:0")
    plain = fit(directory / "control.json", arm, steps, (), "cuda:0")
    differences = {}
    for filename in ("raw.safetensors", "critic.safetensors"):
        left = load_file(str(directory / "observed.weights" / filename))
        right = load_file(str(directory / "control.weights" / filename))
        if left.keys() != right.keys():
            raise ValueError(f"Differing state keys for {arm} {filename}")
        differences[filename] = [k for k in left if not torch.equal(left[k], right[k])]
    exact = (observed["score"] == plain["score"] and observed["data_sha256"] == plain["data_sha256"]
             and not any(differences.values()))
    atomic_json(directory / "parity.json", dict(exact=exact, differing=differences,
                scores=[observed["score"], plain["score"]], data_sha256=observed["data_sha256"]))
    if not exact:
        raise RuntimeError(f"Observer changed a matched {arm} fit")


def read_pair(root, arm, steps):
    directory = root / f"steps-{steps}" / arm
    if not read(directory / "parity.json")["exact"]:
        raise ValueError("Only exact pairs can enter the gradient comparison")
    row = read(directory / "observed.json")
    return dict(rows=row["loss_paths"], archive=row["archive"], score=row["score"],
                data_sha256=row["data_sha256"], parity_sha256=sha(directory / "parity.json"))


def measure(root, steps):
    def worker(index_arm):
        index, arm = index_arm
        directory = root / f"steps-{steps}" / arm
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / "parity.json").is_file():
            gpu = index % 2
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            with (directory / "run.log").open("a") as log:
                launch_fit([sys.executable, "-u", str(Path(__file__).resolve()), str(root),
                            "--arm", arm, "--steps", str(steps)], gpu, env, log)
        return arm, read_pair(root, arm, steps)
    with ThreadPoolExecutor(len(ARMS)) as pool:
        return dict(pool.map(worker, enumerate(ARMS)))


def manage(root):
    while not (root / "pilot.json").exists():
        if (root / "observer-error.json").is_file():
            raise RuntimeError("CPU observer parity failed")
        time.sleep(10)
    if not all(row["exact"] for row in read(root / "pilot.json").values()):
        raise ValueError("CPU parity required")
    spec = dict(seed=SEED, device="CUDA", arms=list(ARMS), ticks=list(TICKS), steps=[64, 448],
                source={p.name: sha(p) for p in [Path(__file__), HERE / "stock_loss_paths.py",
                        HERE / "effect_trials.py", HERE / "loss_path_screen.py"]},
                pilot_sha256=sha(root / "pilot.json"), neon_sha256=sha(root / "neon/answer.md"),
                gate="Across paired ticks 1..64, mean logit-only descent projection on native residual must exceed the permuted arm. Bitwise G/D and equal held-out scores required at each horizon.")
    dest = root / "long-protocol.json"
    if dest.is_file() and read(dest) != spec:
        raise ValueError("Long protocol differs")
    atomic_json(dest, spec)
    if (root / "decision.json").is_file():
        return
    first = measure(root, 64)
    projections = {arm: statistics.mean(row["field"]["logit_toward_projection"] for row in arm_data["rows"])
                   for arm, arm_data in first.items()}
    advance = projections["edit-quadratic"] > projections["permuted-quadratic"]
    gate = dict(advanced=advance, mean_logit_toward_projection=projections)
    atomic_json(root / "gate.json", gate)
    final = measure(root, 448) if advance else {}
    atomic_json(root / "decision.json", dict(study="live stock loss decomposition", seed=SEED,
                effect="quadrant", gate=gate, diagnostic=True, solved=False, promoted=None,
                steps64=first, steps448=final))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--steps", type=int, choices=(64, 448))
    args = parser.parse_args()
    if args.arm:
        run_pair(args.root.resolve(), args.arm, args.steps)
    else:
        manage(args.root.resolve())

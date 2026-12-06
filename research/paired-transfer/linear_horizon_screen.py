"""Test the terminal 3000-step exposure of a signed neutral-caption spatial gate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
from statistics import fmean
import sys

from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS, HERE, PRODUCT, launch_fit, read, run_fits, save

LINEAR, DONOR, SQUARE = "factor-linear", "factor-linear-donor", "factor-sparse"
ARMS = {name: (name, 3000) for name in (LINEAR, DONOR, SQUARE)}
DEV = (51001, 51002)
FRESH = (56101, 56209, 56317, 56431, 56543)
TICKS = (448, 1024, 2048, 3000)


def phase(directory, seeds):
    failures = run_fits(directory, list(ARMS), seeds, ARMS, located=True, workers=8,
                        record_divergence=True, milestones=TICKS)
    if failures:
        return {}, {}, failures

    def evaluate(job):
        index, (effect, arm, seed) = job
        fit = directory / effect / arm / f"{seed}.json"
        row = read(fit)
        reference = read(directory / effect / LINEAR / f"{seed}.json")
        if (row["data_sha256"], row["train_norm"]) != (reference["data_sha256"], reference["train_norm"]):
            raise ValueError("Control was trained on different scenes or physical scale")
        if row["actual_sigma"] != .03 or row["schedule_horizon"] != 3000 or row["coordinate_gate"]["batch"] != 8:
            raise ValueError("Native training configuration differs")
        for name, expected in row["archive"].items():
            if digest(fit.with_suffix(".weights") / name) != expected:
                raise ValueError(f"Terminal {name} failed verification")
        result = fit.with_suffix(".milestones") / "evaluation.json"
        if not result.exists():
            gpu = index % 2
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=f"{PRODUCT}:/tmp/pgan-libs162-fixed")
            with result.with_suffix(".log").open("a") as log:
                launch_fit([sys.executable, str(HERE / "horizon_replay.py"), str(fit)], gpu, env, log)
        replay = read(result)
        if replay["terminal_receipt"] != digest(fit):
            raise ValueError("Historical replay refers to another result")
        return (arm, seed, effect), replay["milestones"]

    jobs = [(effect, arm, seed) for effect in EFFECTS for seed in seeds for arm in ARMS]
    with ThreadPoolExecutor(4) as pool:
        measurements = dict(pool.map(evaluate, enumerate(jobs)))
    history = {}
    for tick in TICKS:
        arms = {}
        for arm in ARMS:
            per_seed = {}
            for seed in seeds:
                rows = {e: measurements[arm, seed, e][str(tick)] for e in EFFECTS}
                effects = {e: r["selected"]["score"] for e, r in rows.items()}
                spatial = rows["quadrant"]
                per_seed[seed] = dict(score=fmean(effects.values()), effects=effects,
                    inside=spatial["diagnostics"]["output_energy_in_region"],
                    mask_swap_drop=spatial["mask_swap"]["drop"],
                    norm_cv=spatial["diagnostics"]["norm_ratio_cv"], cosine=spatial["diagnostics"]["mean_cosine"])
            arms[arm] = dict(score=fmean(row["score"] for row in per_seed.values()), seeds=per_seed,
                effects={e: fmean(row["effects"][e] for row in per_seed.values()) for e in EFFECTS})
        history[tick] = arms
    return history[TICKS[-1]], history, {}


def main(folder, shams):
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = read(folder / "neon/receipt.json")
    if receipt["reported_model"] != "google/gemini-4-neon" or digest(folder / "neon/answer.md") != receipt["answer_sha256"]:
        raise ValueError("Neon design receipt differs")
    for name in ("toy.py", "located_score.py", "located_shams.py"):
        if digest(HERE / name) != read(shams)["source"][name]:
            raise ValueError(f"Benchmark identity differs for {name}")
    sources = [Path(__file__), *(HERE / n for n in ("effect_trials.py", "native_milestones.py",
        "horizon_replay.py", "reachability_screen.py", "shared_displacement_probe.py", "located_archive.py",
        "toy.py", "located_score.py")), *(PRODUCT / n for n in ("lumen_studio/coordinate_gate.py",
        "lumen_studio_scoped/training.py", "lumen_studio/particles.py", "lumen_studio/comparison.py"))]
    spec = dict(primary=PROTOCOL, effects=EFFECTS, dev=DEV, fresh=FRESH, arms=ARMS, milestones=TICKS,
        shams=digest(shams), neon=receipt["answer_sha256"], terminal=3000,
        selection="Both seeds independently need final three-effect mean >=75, every effect >=65, "
        "mean margin >=25 over donor and >=15 over squared, and quadrant mask swap >=20. "
        "Vs same-schedule 448, mean gain >=15, both inside energy and mask swap increase. "
        "Severe late deterioration vetoes confirmation: both intermediate checkpoints exceed the final mean "
        "by >=10 points and both have higher quadrant cosine and mask drop. "
        "Five disjoint fresh seeds need mean >=95 and >=4/5 matched wins vs each control.",
        source={str(p.relative_to(PRODUCT)): digest(p) for p in sources})
    proto = folder / "protocol.json"
    if proto.exists() and read(proto) != json.loads(json.dumps(spec)):
        raise ValueError("Fixed-horizon protocol changed")
    save(proto, spec)
    if (folder / "decision.json").exists():
        return
    rows, history, failures = phase(folder, DEV)
    if failures:
        save(folder / "decision.json", dict(divergences=failures, solved=False, promoted=None))
        return
    criteria = {}
    for s in DEV:
        terminal = rows[LINEAR]["seeds"][s]
        early = history[448][LINEAR]["seeds"][s]
        mid = [history[t][LINEAR]["seeds"][s] for t in (1024, 2048)]
        severe = all(r["score"] >= terminal["score"] + 10 and r["cosine"] > terminal["cosine"]
                     and r["mask_swap_drop"] > terminal["mask_swap_drop"] for r in mid)
        criteria[s] = dict(duration=terminal["score"] - early["score"] >= 15,
            inside=terminal["inside"] > early["inside"], swap_growth=terminal["mask_swap_drop"] > early["mask_swap_drop"],
            swap=terminal["mask_swap_drop"] >= 20, score=terminal["score"] >= 75,
            effects=min(terminal["effects"].values()) >= 65, sustained=not severe,
            donor=terminal["score"] - rows[DONOR]["seeds"][s]["score"] >= 25,
            square=terminal["score"] - rows[SQUARE]["seeds"][s]["score"] >= 15)
    eligible = all(all(r.values()) for r in criteria.values())
    result = dict(screen=rows, trajectory=history, criteria=criteria, eligible=eligible, solved=False, promoted=None)
    save(folder / "screen.json", result)
    if eligible:
        fresh, historical, failures = phase(folder / "confirmation", FRESH)
        if failures:
            result["confirmation_divergences"] = failures
        else:
            wins = {a: sum(fresh[LINEAR]["seeds"][s]["score"] > fresh[a]["seeds"][s]["score"]
                           for s in FRESH) for a in (DONOR, SQUARE)}
            solved = fresh[LINEAR]["score"] >= 95 and min(wins.values()) >= 4
            result.update(confirmation=fresh, confirmation_trajectory=historical, wins=wins,
                          solved=solved, promoted=LINEAR if solved else None)
    save(folder / "decision.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("shams", type=Path)
    args = parser.parse_args()
    main(args.folder.resolve(), args.shams.resolve())

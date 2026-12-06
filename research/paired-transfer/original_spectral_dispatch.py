"""Register, dispatch and audit the response-fidelity matrix-initialization study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import fmean, stdev
import sys

from balanced_toy_admission import dispatch
from original_weight_match import ARM_FREE, ARM_SN, CHECKPOINTS, SEEDS, SOURCE, cpu_check

HERE = Path(__file__).resolve().parent
STOCK = "paired_mlp_sn"
ORDINARY = "paired_mlp_no_sn"
T_ONE, T_TWO = 2.919985580353724, 4.302652729696142


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def paired(values):
    m = fmean(values)
    se = stdev(values) / math.sqrt(len(values))
    return dict(differences=values, mean=m, lower_one_sided95=m-T_ONE*se, upper_one_sided95=m+T_ONE*se,
                two_sided95=[m-T_TWO*se, m+T_TWO*se])


def outcome(root, historical):
    archive = read(historical)
    ref = {item["seed"]: item for item in archive[STOCK]}
    prior_free = {item["seed"]: item for item in archive[ORDINARY]}
    measured = {}
    for seed in SEEDS:
        pair = {}
        for arm in (ARM_SN, ARM_FREE):
            path = root / f"{seed}-{arm}.json"
            if path.with_suffix(".failed.json").exists():
                if path.exists():
                    raise ValueError("A fit has both a failure and a result")
                pair[arm] = dict(failed=read(path.with_suffix(".failed.json")))
                continue
            row = read(path)
            if (row["seed"], row["arm"], row["steps"], row["batch_size"], row["preset"], row["engine"],
                row["pg_version"], row["source_sha256"], row["pilot"]) != (
                      seed, arm, 3000, 32, "unified_v17", "ConditionalParticleGAN", "0.16.2", SOURCE, False):
                raise ValueError("Unexpected native fit identity: " + str(path))
            if (sorted(map(int, row["eval_at"])) != list(CHECKPOINTS)
                    or not math.isfinite(row["paired_mse"]) or not math.isfinite(row["pair_id_accuracy"])):
                raise ValueError("Incomplete or nonfinite end point")
            pair[arm] = dict(mse=row["paired_mse"], pair_id=row["pair_id_accuracy"], initial=row["initial"],
                             baseline=row["baseline_paired_mse"], final_losses=row["final_losses"],
                             by_step=row["eval_at"], wall_seconds=row["wall_seconds"], gpu_memory=row["gpu_memory"],
                             source_sha256=digest(path))
        if all("failed" not in record for record in pair.values()):
            if (pair[ARM_SN]["initial"] != pair[ARM_FREE]["initial"]
                    or pair[ARM_SN]["baseline"] != pair[ARM_FREE]["baseline"]):
                raise ValueError(f"Initial effective matrices, RNG or references differ for seed {seed}")
        pair["archived_sn"] = ref[seed]
        pair["archived_raw_weight_ordinary"] = prior_free[seed]
        measured[str(seed)] = pair
    if any("failed" in pair[arm] for pair in measured.values() for arm in (ARM_SN, ARM_FREE)):
        return dict(verdict="incomplete or divergent", pairs=measured)
    delta = {key: paired([pair[ARM_FREE][key]-pair[ARM_SN][key] for pair in measured.values()])
             for key in ("mse", "pair_id")}
    mse, ident = delta["mse"], delta["pair_id"]
    adequate = (max(mse["differences"]) <= .020 and min(ident["differences"]) >= -.030
                and mse["upper_one_sided95"] <= .020 and ident["lower_one_sided95"] >= -.030)
    loss = mse["lower_one_sided95"] > .020 and min(mse["differences"]) > 0
    drift = any(abs(pair[ARM_SN][key] - pair["archived_sn"][old]) > .001
                for pair in measured.values() for key, old in (("mse", "paired_mse"), ("pair_id", "pair_id")))
    verdict = "adequate on this matched panel" if adequate else "material MSE loss" if loss else "inconclusive"
    return dict(verdict=verdict, numerical_replay_drift=drift, paired=delta, pairs=measured)


def run(root, reservation, historical):
    root.mkdir(exist_ok=True, parents=True)
    paths = [HERE / p for p in ("ORIGINAL_SPECTRAL_INIT.md", "original_weight_match.py", "paired_form_113fb9e.py")]
    cfg = {p.name: digest(p) for p in paths}
    cfg["published_historical_panel"] = digest(historical)
    reg = root / "registration.json"
    if reg.exists() and read(reg) != cfg:
        raise ValueError("Source registration differs")
    save(reg, cfg)
    cpu_check()

    def fit(seed, arm, budget, pilot=False):
        path = root / (f"pilot-{seed}.json" if pilot else f"{seed}-{arm}.json")
        failed = path.with_suffix(".failed.json")
        if path.exists() or failed.exists():
            return
        cmd = [sys.executable, "-u", str(HERE / "original_weight_match.py"), "--seed", str(seed),
               "--arm", arm, "--gpu-budget-mib", str(budget), "--output", str(path)]
        if pilot:
            cmd.append("--pilot")
        try:
            with path.with_suffix(".log").open("a") as log:
                dispatch(cmd, seed % 2, os.environ.copy(), log, reservation, root.parent/"gpu-admissions.jsonl")
        except Exception as exc:
            if not failed.exists():
                save(failed, dict(seed=seed, arm=arm, pilot=pilot, reason=repr(exc)))
            if pilot:
                raise

    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(20261203, ARM_FREE, 2048, pilot=True)
        pilot = read(root/"pilot-20261203.json")
        peak = pilot["gpu_memory"]["driver_peak_mib"]
        # The observer samples driver memory. Torch's allocator peak additionally bounds short tensor bursts.
        reserved = math.ceil(pilot["gpu_memory"]["torch_reserved_bytes"]/(1024**2))
        budget = max(peak, reserved) + 450
        save(root/"admission.json", dict(pilot_peak_mib=peak, torch_reserved_peak_mib=reserved,
                                        per_confirmatory_fit_mib=budget))
        with ThreadPoolExecutor(6) as pool:
            jobs = [pool.submit(fit, seed, arm, budget) for seed in SEEDS for arm in (ARM_SN, ARM_FREE)]
            for job in jobs:
                job.result()
        save(root/"decision.json", outcome(root, historical))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "reservation", "historical"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    run(args.root, args.reservation, args.historical)

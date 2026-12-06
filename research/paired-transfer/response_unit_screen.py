"""Separate the effect of stock response units from the physical noise seen by the critic."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
from statistics import fmean
import sys
import time

from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS, HERE, PRODUCT, launch_fit, read, save
from response_units import ARMS, BASE, HIGH, HIGH_SHUFFLED, LOW, NOISE, SHUFFLED, settings

DEV = (41009, 41017)
FRESH = (51113, 51217, 51329, 51437, 51539)
MAIN = (BASE, HIGH, NOISE, LOW, SHUFFLED)
PLAIN = {HIGH: BASE, LOW: NOISE}
NULL = {HIGH: HIGH_SHUFFLED, LOW: SHUFFLED}


def phase(folder, arms, seeds):
    jobs = [(effect, arm, seed) for seed in seeds for effect in EFFECTS for arm in arms]
    def worker(slot):
        gpu = slot % 2
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        for effect, arm, seed in jobs[slot::4]:
            path = folder / effect / arm / f"{seed}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            failed = path.with_suffix(".diverged.json")
            if not path.exists() and not failed.exists():
                with path.with_suffix(".log").open("a") as log:
                    launch_fit([sys.executable, "-u", str(HERE/"effect_trials.py"), "--recipe", arm,
                                "--effect", effect, "--seed", str(seed), "--extended", "--located",
                                "--steps", "448", "--output", str(path)], gpu, env, log)
            if failed.exists():
                failure = read(failed)
                if (failure["recipe"], failure["effect"], failure["seed"]) != (arm, effect, seed):
                    raise ValueError("Wrong divergence record")
                continue
            row = read(path)
            if (row["recipe"], row["effect"], row["seed"], row["steps"], row["protocol"],
                row["training_method"]) != (arm, effect, seed, 448, PROTOCOL, "stock-unified_v17"):
                raise ValueError("Mismatched stock fit")
            units = row["response_units"]
            assert all(units[k] == v for k,v in settings(arm, row["geometry"]["training_edit_rms"]).items())
            assert row["actual_sigma"] == units["sigma"] and row["geometry"]["coordinate_mode"] == units["critic"]
            assert [r["tick"] for r in units["trace"]] == [1,16,448]
            weights = path.with_suffix(".weights")
            raw = read(weights/"raw.engine.json")
            assert raw["completed_steps"] == 448 and raw["weights"] == "live"
            assert all(digest(weights/k) == v for k,v in row["archive"].items())
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker, range(4)))
    results, failures = {}, {}
    for arm in arms:
        per_seed = {}
        for seed in seeds:
            scores = {}
            for effect in EFFECTS:
                path = folder/effect/arm/f"{seed}.json"
                if path.with_suffix(".diverged.json").is_file():
                    failures[str(path.relative_to(folder))] = read(path.with_suffix(".diverged.json"))
                    continue
                row = read(path)
                base = folder/effect/arms[0]/f"{seed}.json"
                if base.exists():
                    peer = read(base)
                    assert row["data_sha256"] == peer["data_sha256"] and row["train_norm"] == peer["train_norm"]
                    assert row["response_units"]["training_edit_rms"] == peer["response_units"]["training_edit_rms"]
                scores[effect] = row["score"]
                if effect == "quadrant":
                    energy = row["diagnostics"]["selected"]["output_energy_in_region"]
            if len(scores) == len(EFFECTS):
                per_seed[seed] = dict(score=fmean(scores.values()), effects=scores, inside=energy)
        if len(per_seed) == len(seeds):
            results[arm] = dict(score=fmean(r["score"] for r in per_seed.values()), seeds=per_seed,
                                effects={e:fmean(r["effects"][e] for r in per_seed.values()) for e in EFFECTS})
    return results, failures


def passes_units(results, arm, seeds):
    if arm not in results or PLAIN[arm] not in results:
        return False
    def by_seed(s):
        full = results[arm]["seeds"][s]
        control = results[PLAIN[arm]]["seeds"][s]
        return (full["score"] - control["score"] >= 10 and
                full["effects"]["quadrant"] - control["effects"]["quadrant"] >= 15 and full["inside"] >= .50)
    return all(by_seed(s) for s in seeds)


def passes_space(results, arm, seeds):
    return NULL[arm] in results and all(results[arm]["seeds"][s]["effects"]["quadrant"] -
                  results[NULL[arm]]["seeds"][s]["effects"]["quadrant"] >= 10 for s in seeds)


def main(folder, shams):
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder/"run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = read(folder/"neon/receipt.json")
    assert receipt["reported_model"] == "google/gemini-4-neon"
    assert digest(folder/"neon/answer.md") == receipt["answer_sha256"]
    assert digest(folder/"neon/question.txt") == receipt["question_sha256"]
    for name in ("toy.py","located_score.py","located_shams.py"):
        assert digest(HERE/name) == read(shams)["source"][name]
    preflight = folder/"preflight/verified.json"
    while not preflight.exists():
        time.sleep(10)
    assert read(preflight)["verified"]
    files = [Path(__file__), HERE/"response_unit_preflight.py", HERE/"response_units.py", HERE/"effect_trials.py", HERE/"toy.py", HERE/"located_score.py",
             HERE/"located_archive.py", HERE/"reachability_screen.py", PRODUCT/"lumen_studio/edit_coordinate_critic.py",
             PRODUCT/"lumen_studio_scoped/training.py", PRODUCT/"lumen_studio/shared_displacement.py"]
    spec = dict(primary=PROTOCOL, arms={a:[a,448] for a in ARMS}, dev=list(DEV), fresh=list(FRESH),
                effects=list(EFFECTS), shams=digest(shams), preflight_sha256=digest(preflight), neon=receipt["answer_sha256"],
                controls="Five initial cells; high-noise shuffled arm opens when its aligned arm beats its matched plain-unit control by the specified margin.",
                preflight="At matching physical noise, max absolute native candidate and initial critic logit difference <1e-6 and sample norm ratio 1/training RMS.",
                selection="Both new development seeds: +10 mean and +15 quadrant over matched plain units, +10 quadrant over matched shuffled sites, quadrant in-region energy >=.50. Fresh mean >=95 and >=4 wins per matched control.",
                source={str(p.resolve().relative_to(PRODUCT)):digest(p) for p in files})
    protocol = folder/"protocol.json"
    if protocol.is_file() and read(protocol) != spec:
        raise ValueError("Sealed response-unit protocol differs")
    save(protocol, spec)
    if (folder/"decision.json").exists():
        return
    dev, failures = phase(folder, MAIN, DEV)
    if passes_units(dev, HIGH, DEV):
        extra, failed = phase(folder, [BASE, HIGH_SHUFFLED], DEV)
        dev.update(extra); failures.update(failed)
    candidates = [a for a in (HIGH,LOW) if passes_units(dev,a,DEV) and passes_space(dev,a,DEV)]
    outcome = dict(screen=dev, divergences=failures, eligible=candidates, solved=False, promoted=None)
    save(folder/"screen.json",outcome)
    if candidates:
        winner = max(candidates,key=lambda a:dev[a]["score"])
        controls = [PLAIN[winner],NULL[winner]]
        fresh, failed = phase(folder/"confirmation", [winner,*controls], FRESH)
        outcome["confirmation"] = fresh
        outcome["confirmation_divergences"] = failed
        if all(a in fresh for a in (winner,*controls)):
            wins = {a:sum(fresh[winner]["seeds"][s]["score"]>fresh[a]["seeds"][s]["score"] for s in FRESH)
                    for a in controls}
            solved = fresh[winner]["score"] >= 95 and min(wins.values()) >= 4
            outcome.update(wins=wins, solved=solved, promoted=winner if solved else None)
    save(folder/"decision.json",outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("shams",type=Path)
    args = parser.parse_args()
    main(args.folder.resolve(),args.shams.resolve())

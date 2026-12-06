"""Evaluate competition for spatial mask mass on the fixed stock-adversarial toy."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import fmean

from located_score import PROTOCOL
from located_screen import digest
from lumen_studio.coordinate_gate import SIMPLEX_MIX, UNIFORM_MIX
from reachability_screen import EFFECTS, HERE, PRODUCT, read, run_fits, save

BASE = "factor-linear"
ARMS = {a: (a, 448) for a in (SIMPLEX_MIX, UNIFORM_MIX, BASE)}
DEV = (46301, 46411)
FRESH = (60103, 60217, 60331, 60443, 60559)


def phase(directory, seeds, effects):
    failures = run_fits(directory, list(ARMS), seeds, ARMS, located=True, workers=6,
                        record_divergence=True, effects=effects)
    if failures:
        return {}, failures
    arms = {}
    for a in ARMS:
        seeds_out = {}
        for seed in seeds:
            results = {}
            for effect in effects:
                fit = directory / effect / a / f"{seed}.json"
                row = read(fit)
                control = read(directory / effect / BASE / f"{seed}.json")
                if (row["data_sha256"], row["train_norm"]) != (control["data_sha256"], control["train_norm"]):
                    raise ValueError("Unmatched training data or effect scale")
                if (row["protocol"], row["actual_sigma"], row["schedule_horizon"],
                    row["coordinate_gate"]["row_exposures"]) != (PROTOCOL, .03, 1024, 3584):
                    raise ValueError("Unexpected native method or exposures")
                for name, sha in row["archive"].items():
                    if digest(fit.with_suffix(".weights") / name) != sha:
                        raise ValueError(f"Invalid {name} for {fit}")
                results[effect] = row
            q = results["quadrant"]
            scores = {e: r["score"] for e, r in results.items()}
            seeds_out[seed] = dict(score=fmean(scores.values()), effects=scores, spill=q["selected"]["full_spill"],
                inside=q["diagnostics"]["selected"]["output_energy_in_region"], swap=q["mask_swap"]["drop"])
            if a == UNIFORM_MIX and abs(q["mask_swap"]["drop"]) > 1e-6:
                raise ValueError("Shuffling a fixed uniform mask changed its native prediction")
        arms[a] = dict(seeds=seeds_out, score=fmean(r["score"] for r in seeds_out.values()),
                       effects={e: fmean(r["effects"][e] for r in seeds_out.values()) for e in effects})
    return arms, {}


def main(folder, shams, discovery):
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = read(folder / "neon/receipt.json")
    if receipt["reported_model"] != "google/gemini-4-neon" or digest(folder / "neon/answer.md") != receipt["answer_sha256"]:
        raise ValueError("Unverified experiment design")
    for name in ("toy.py", "located_score.py", "located_shams.py"):
        if digest(HERE / name) != read(shams)["source"][name]:
            raise ValueError(f"Changed benchmark {name}")
    files = [Path(__file__), *(HERE / n for n in ("effect_trials.py", "reachability_screen.py", "toy.py",
        "located_score.py", "located_archive.py", "shared_displacement_probe.py")), *(PRODUCT / n for n in (
        "lumen_studio/coordinate_gate.py", "lumen_studio_scoped/training.py", "lumen_studio/particles.py"))]
    spec = dict(primary=PROTOCOL, dev=DEV, fresh=FRESH, arms=ARMS, effects=EFFECTS,
        phase_effects=dict(screen=["quadrant"], confirmation=EFFECTS), shams=digest(shams), neon=receipt["answer_sha256"],
        discovery=digest(discovery / "decision.json"),
        selection="Both 448-update development backbones need quadrant >=45, >=15 over the signed "
        "control, uniform control and shuffled masks, >=.80 output energy in region and <=.12 full-dose spill. "
        "Then five disjoint backbones with all three effects require mean >=95 and >=4 wins over each fitted control.",
        initialization="Neutral signed feature heads; zero location logits and mixture weights, mixture bias 0, "
        "temperature 1+softplus(-2); exact unit mean per scene. Uniform ablation bypasses all location weights.",
        source={str(p.relative_to(PRODUCT)): digest(p) for p in files})
    path = folder / "protocol.json"
    if path.exists() and read(path) != json.loads(json.dumps(spec)):
        raise ValueError("Sealed protocol changed")
    save(path, spec)
    if (folder / "decision.json").exists():
        return
    dev, failures = phase(folder, DEV, ("quadrant",))
    if failures:
        save(folder / "decision.json", dict(divergences=failures, solved=False, promoted=None))
        return
    criteria = {}
    for seed in DEV:
        new = dev[SIMPLEX_MIX]["seeds"][seed]
        old = dev[BASE]["seeds"][seed]
        if abs(old["score"] - read(discovery / f"replay-{seed}.json")["heldout"]["intact"]["score"]) > 1e-5:
            raise ValueError("Independent signed baseline did not reproduce its archive")
        criteria[seed] = dict(score=new["score"] >= 45, inside=new["inside"] >= .80, spill=new["spill"] <= .12,
            training=new["score"] - old["score"] >= 15, uniform=new["score"] - dev[UNIFORM_MIX]["seeds"][seed]["score"] >= 15,
            swap=new["swap"] >= 15)
    eligible = all(all(v.values()) for v in criteria.values())
    result = dict(screen=dev, criteria=criteria, eligible=eligible, solved=False, promoted=None)
    save(folder / "screen.json", result)
    if eligible:
        fresh, failures = phase(folder / "confirmation", FRESH, EFFECTS)
        if failures:
            result["confirmation_divergences"] = failures
        else:
            wins = {a: sum(fresh[SIMPLEX_MIX]["seeds"][s]["score"] > fresh[a]["seeds"][s]["score"]
                           for s in FRESH) for a in (BASE, UNIFORM_MIX)}
            solved = fresh[SIMPLEX_MIX]["score"] >= 95 and min(wins.values()) >= 4
            result.update(confirmation=fresh, wins=wins, solved=solved, promoted=SIMPLEX_MIX if solved else None)
    save(folder / "decision.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "shams", "discovery"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    main(args.folder.resolve(), args.shams.resolve(), args.discovery.resolve())

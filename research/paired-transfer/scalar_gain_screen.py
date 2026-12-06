"""Train the selected caption model with one scalar field gain, comparing locked controls."""
import argparse
import fcntl
from pathlib import Path

from effect_trials import EFFECTS, SCALAR_GAIN
from located_score import PROTOCOL
from located_screen import digest
from mask_free_noise_screen import DEV
from portable_critic_screen import FULL, check_pair, phase, receipt, summarize
from reachability_screen import HERE, PRODUCT, read, save

BASE = "baseline"
ARMS = (SCALAR_GAIN, FULL, BASE)
FRESH = (83117, 83311, 83537, 83719, 83911)


def validate_generators(scalar_path, full_path):
    def policies(path):
        scoped = read(path.with_suffix(".weights") / "raw.scoped.json")
        return {p["name"]: p["after_sha256"] for p in scoped["initialization"]["parameter_policies"]}
    scalar, full = policies(scalar_path), policies(full_path)
    removed = {n for n in full if n.startswith("adapter.field_blend.mask.")}
    if len(removed) != 3 or scalar != {k: v for k, v in full.items() if k not in removed}:
        raise ValueError("The generator or critic changed initial parameters outside the three removed map tensors")
    row = read(scalar_path)
    if (row["factor_initial"]["spatial_mask"] or row["geometry"]["spatial_mask"]
            or row["geometry"]["field_gain"] != "one-learned-scalar"):
        raise ValueError("Candidate has the wrong field gain")


def evaluate(folder, seeds, sources):
    results = phase(folder, seeds, sources, arms=ARMS, workers=2)
    for seed in seeds:
        for effect in EFFECTS:
            pair = results[str(seed)][effect]
            if "score" in pair[SCALAR_GAIN] and "score" in pair[FULL]:
                if pair[SCALAR_GAIN]["critic_parameters"] != pair[FULL]["critic_parameters"]:
                    raise ValueError("Initial critics differ")
                def path(arm):
                    return sources.get(arm, folder) / effect / arm / f"{seed}.json"
                validate_generators(path(SCALAR_GAIN), path(FULL))
    return results, summarize(results, ARMS)


def passes(summary, wins, margin):
    means = summary["means"]
    if any(means[a] is None for a in ARMS):
        return False
    def wins_control(control, tolerance):
        return (means[SCALAR_GAIN] + tolerance > means[control] and
                sum(v[SCALAR_GAIN] + tolerance > v[control] for v in summary["by_seed"].values()) >= wins)
    return wins_control(FULL, margin) and wins_control(BASE, 0.)


def main(folder, ref, ordinary, scalar_pilot, full_pilot):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pilot = {a: receipt(p, 75131, "constant", a, steps=1)
                 for a, p in ((SCALAR_GAIN, scalar_pilot), (FULL, full_pilot))}
        check_pair(pilot)
        validate_generators(scalar_pilot, full_pilot)
        if pilot[SCALAR_GAIN]["initial_state"]["critic"] != pilot[FULL]["initial_state"]["critic"]:
            raise ValueError("The paired preflight critic buffers or parameters differ")
        protocol = dict(metric=PROTOCOL, updates=448, seeds=list(DEV), fresh=list(FRESH), arms=list(ARMS),
                        screen="Advance if the candidate is within one point of the full model and beats the "
                               "product base on the mean and on at least two of three development backbones.",
                        qualification="95 mean and four of five wins over both controls with no margin.",
                        preflight=pilot, source={str(p.relative_to(PRODUCT)): digest(p) for p in
                            (Path(__file__), HERE / "effect_trials.py", HERE / "portable_critic_screen.py",
                             HERE / "located_score.py", PRODUCT / "lumen_studio/particles.py",
                             PRODUCT / "lumen_studio/shared_displacement.py", PRODUCT / "lumen_studio_scoped/training.py")})
        if (folder / "protocol.json").exists() and read(folder / "protocol.json") != protocol:
            raise ValueError("Registered scalar comparison changed")
        save(folder / "protocol.json", protocol)
        if (folder / "decision.json").exists():
            return
        dev, screen = evaluate(folder, DEV, {FULL: ref, BASE: ordinary})
        save(folder / "development-evidence.json", dev)
        result = dict(screen=screen, advanced=passes(screen, 2, 1.), solved=False)
        save(folder / "screen.json", result)
        if result["advanced"]:
            fresh, confirmation = evaluate(folder / "confirmation", FRESH, {})
            save(folder / "confirmation-evidence.json", fresh)
            result.update(confirmation=confirmation, solved=passes(confirmation, 4, 0.)
                          and confirmation["means"][SCALAR_GAIN] >= 95.)
        save(folder / "decision.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "ref", "ordinary", "scalar_pilot", "full_pilot"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(**{k: v.resolve() for k, v in vars(args).items()})

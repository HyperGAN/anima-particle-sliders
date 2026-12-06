"""Fit the missing shipped comparator to the nine-backbone scalar-rate panel."""
import argparse
import fcntl
from pathlib import Path
from statistics import fmean

from generator_rate_screen import EFFECTS, matched, phase, record
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE, PRODUCT, read, save


SEEDS = (89119, 89333, 89531, 89707, 89917, 90127, 90313, 90529, 90709)
CANDIDATES = ("scalar-2x", "scalar-4x")


def frozen_comparators(archive):
    evidence = read(archive / "independent-evidence.json")
    if set(evidence) != {str(s) for s in SEEDS}:
        raise ValueError("Expected the nine previously published rate backbones")
    rows = {}
    for seed in SEEDS:
        rows[str(seed)] = {}
        for effect in EFFECTS:
            cell = {}
            for arm in CANDIDATES:
                path = archive / "independent" / effect / arm / f"{seed}.json"
                native = record(path, seed, effect, arm, 448)
                if native != evidence[str(seed)][effect][arm]:
                    raise ValueError("Independent rate arm differs from its archived measurement")
                cell[arm] = native
            matched(cell)
            rows[str(seed)][effect] = cell
    return rows


def combined(root, archive):
    rows = frozen_comparators(archive)
    for seed in SEEDS:
        for effect in EFFECTS:
            cell = rows[str(seed)][effect]
            path = root / "fits" / effect / "baseline" / f"{seed}.json"
            cell["baseline"] = record(path, seed, effect, "baseline", 448)
            matched(cell)
    return rows


def compare(rows, candidate):
    arms = ("baseline", candidate)
    for effects in rows.values():
        if any("score" not in cell[arm] for cell in effects.values() for arm in arms):
            return dict(complete=False, supported=False)
    def means(cells, key):
        return {arm: fmean(cell[arm][key] for cell in cells) for arm in arms}
    all_cells = [cell for effects in rows.values() for cell in effects.values()]
    paired = {seed: fmean(cell[candidate]["score"] - cell["baseline"]["score"] for cell in effects.values())
              for seed, effects in rows.items()}
    delta = fmean(paired.values())
    wins = sum(d > 0 for d in paired.values())
    return dict(complete=True, calibrated=means(all_cells, "score"), nominal=means(all_cells, "unit_score"),
                by_seed=paired, mean=delta, wins=wins, supported=delta > 0 and wins >= 7,
                effects={e: means([effects[e] for effects in rows.values()], "score") for e in EFFECTS})


def main(root, archive):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = dict(metric=PROTOCOL, seeds=SEEDS, effects=EFFECTS, candidates=CANDIDATES,
                        updates=448, batch_size=2, horizon=1024,
                        question="Do the two grid-free rates beat the shipped paired base on the full nine-backbone rate panel?",
                        rule="Require a positive mean calibrated difference and at least seven of nine backbone wins per rate. Treat any divergence as incomplete. Report all effects and nominal scores. These scalar arms were previously published; only the matched base fits are new.",
                        frozen_evidence=digest(archive / "independent-evidence.json"),
                        source={p.name: digest(p) for p in (Path(__file__), HERE / "generator_rate_screen.py",
                                HERE / "effect_trials.py", HERE / "portable_critic_screen.py",
                                HERE / "located_score.py", PRODUCT / "lumen_studio_scoped/training.py")})
        for key in ("seeds", "effects", "candidates"):
            protocol[key] = list(protocol[key])
        registration = root / "protocol.json"
        if registration.exists() and read(registration) != protocol:
            raise ValueError("Nine-backbone base comparison changed")
        save(registration, protocol)
        frozen_comparators(archive)
        phase(root / "fits", SEEDS, ("baseline",), 448, {}, workers=8, separate_cards=True)
        rows = combined(root, archive)
        save(root / "evidence.json", rows)
        save(root / "decision.json", {arm: compare(rows, arm) for arm in CANDIDATES})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("rate_panel", type=Path)
    args = parser.parse_args()
    main(args.output, args.rate_panel)

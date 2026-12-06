"""Test whether both generator rates transfer when retrained on a conditional U-Net."""
import argparse
import fcntl
from pathlib import Path

from generator_rate_screen import ARMS, BASE, DEV, EFFECTS, FULL, phase
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE, PRODUCT, read, save
from toy import UNET


def main(output, controls, cosmos):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code = [HERE / name for name in ("effect_trials.py", "toy.py", "located_archive.py",
                                         "generator_rate_screen.py", "portable_critic_screen.py", Path(__file__).name)]
        code.extend((PRODUCT / "lumen_studio/particles.py", PRODUCT / "lumen_studio_scoped/training.py"))
        protocol = dict(backbone=UNET, metric=PROTOCOL, seeds=list(DEV), effects=list(EFFECTS), arms=list(ARMS),
                        steps=448, batch=2, horizon=1024, cosmos_evidence_sha256=digest(cosmos),
                        question="Does the generator-rate comparison reproduce when trained from scratch on a second network family?",
                        analysis="Include all three effects and all seeds. Report each backbone family separately. "
                                 "This portability check does not change the independent five-seed Cosmos selection.",
                        source={str(p.relative_to(PRODUCT)):digest(p) for p in code})
        path = output / "protocol.json"
        if path.exists() and read(path) != protocol:
            raise ValueError("The registered U-Net rate comparison changed")
        save(path, protocol)
        if (output / "decision.json").exists():
            return
        rows, summary = phase(output, DEV, ARMS, 448, {"scalar-1x":controls, FULL:controls, BASE:controls},
                              backbone=UNET, workers=4)
        reference = read(cosmos)
        for seed, effects in rows.items():
            for effect, arms in effects.items():
                for arm, candidate in arms.items():
                    original = reference[seed][effect][arm]
                    if "score" in original and "score" in candidate and (
                            candidate["data"] != original["data"] or candidate["teacher"] == original["teacher"]):
                        raise ValueError("Scenes must match across families and targets must come from each frozen model")
        save(output / "evidence.json", rows)
        save(output / "decision.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("output", "controls", "cosmos"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    main(args.output.resolve(),args.controls.resolve(),args.cosmos.resolve())

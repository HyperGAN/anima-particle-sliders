"""Fit the selected recipes on a frozen conditional U-Net with the existing toy score."""
import argparse
import fcntl
from pathlib import Path
import time

from effect_trials import EFFECTS
from located_score import PROTOCOL
from mask_free_noise_screen import DEV
from portable_critic_screen import check_pair, phase, receipt, summarize
from scalar_gain_screen import ARMS, BASE, FULL, SCALAR_GAIN, validate_generators
from reachability_screen import HERE, PRODUCT, read, save
from located_screen import digest
from toy import COSMOS, UNET


def verify_cell(paths, seed, effect, backbone, steps):
    cells = {}
    for arm, path in paths.items():
        row = receipt(path, seed, effect, arm, steps)
        cells[arm] = row
        if "score" not in row:
            failed = read(path.with_suffix(".diverged.json"))
            if failed.get("backbone", COSMOS) != backbone:
                raise ValueError("Divergence from a different backbone")
            continue
        if row["model"] != dict(model=backbone, seed=seed, protocol="multi-effect-v1"):
            raise ValueError("Native checkpoint belongs to a different backbone")
        fit = read(path)
        if fit.get("backbone", COSMOS) != backbone:
            raise ValueError("Fit receipt belongs to a different backbone")
    check_pair(cells)
    if "score" in cells[FULL] and "score" in cells[SCALAR_GAIN]:
        validate_generators(paths[SCALAR_GAIN], paths[FULL])
    return cells


def evidence(output, reference, *, wait=False):
    families = {UNET: {}, COSMOS: {}}
    for seed in DEV:
        for effect in EFFECTS:
            for model, sources in ((UNET, {a:output for a in ARMS}), (COSMOS, reference)):
                paths = {a:p / effect / a / f"{seed}.json" for a, p in sources.items()}
                for path in paths.values():
                    while not (path.is_file() or path.with_suffix(".diverged.json").is_file()):
                        if not wait:
                            raise FileNotFoundError(path)
                        time.sleep(20)
                cells = verify_cell(paths, seed, effect, model, 448)
                families[model].setdefault(str(seed), {})[effect] = cells
            for arm in ARMS:
                a, b = (families[model][str(seed)][effect][arm] for model in (COSMOS, UNET))
                if "score" in a and "score" in b:
                    if a["data"] != b["data"] or a["teacher"] == b["teacher"] or a["raw"] == b["raw"]:
                        raise ValueError("Expected identical scenes and independently trained native fields and weights")
    return families


def main(output, pilot, reference):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pilots = verify_cell({a:pilot / (a + ".json") for a in ARMS}, 75131, "constant", UNET, 1)
        if any("score" not in r for r in pilots.values()):
            raise ValueError("Incomplete one-update U-Net preflight")
        files = [HERE / n for n in ("toy.py", "effect_trials.py", "located_score.py", "located_archive.py",
                                     "portable_critic_screen.py", "scalar_gain_screen.py", Path(__file__).name)]
        files += [PRODUCT / "lumen_studio/particles.py", PRODUCT / "lumen_studio_scoped/training.py"]
        protocol = dict(backbones=[COSMOS, UNET], metric=PROTOCOL, updates=448, batch=2, arms=list(ARMS),
                        seeds=list(DEV), effects=list(EFFECTS), pilots=pilots,
                        question="Does each recipe learn an effect when retrained on a different frozen network family?",
                        scope="Development comparison at fixed settings. Both families use identical neutral captions and latent scenes. "
                              "Teachers observe their own frozen model. Each fit selects its half and full dial on the existing calibration split.",
                        source={str(p.relative_to(PRODUCT)):digest(p) for p in files})
        if (output / "protocol.json").exists() and read(output / "protocol.json") != protocol:
            raise ValueError("Registered second-backbone comparison changed")
        save(output / "protocol.json", protocol)
        if (output / "decision.json").exists():
            return
        phase(output, DEV, {}, arms=ARMS, workers=2, fit_args=("--backbone", UNET))
        data = evidence(output, reference, wait=True)
        save(output / "evidence.json", data)
        save(output / "decision.json", {model:summarize(rows, ARMS) for model, rows in data.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "pilot", "scalar", "full", "base"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    main(args.output.resolve(), args.pilot.resolve(),
         {SCALAR_GAIN:args.scalar.resolve(), FULL:args.full.resolve(), BASE:args.base.resolve()})

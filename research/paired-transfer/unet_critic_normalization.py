"""Does the single-gain caption model preserve its score without ongoing critic normalization on U-Nets?"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
from statistics import fmean
import time

from generator_rate_screen import DEV, EFFECTS
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE, PRODUCT, read, save
from scalar_critic_normalization import INITIAL_NORM_ONLY, SCALAR_GAIN, audit, compare_initialization, fit
from toy import UNET
from unet_rate_confirmation import SEEDS


def compare(rows):
    differences = {}
    for seed, effects in rows.items():
        if set(effects) != set(EFFECTS):
            raise ValueError("Missing U-Net effect")
        differences[seed] = {
            effect: cell["plain"]["score"] - cell["stock"]["score"]
            if all("score" in arm for arm in cell.values()) else None
            for effect, cell in effects.items()
        }
    complete = all(v is not None for cells in differences.values() for v in cells.values())
    by_seed = {s: fmean(e.values()) for s, e in differences.items()} if complete else {}
    by_effect = {e: fmean(c[e] for c in differences.values()) for e in EFFECTS} if complete else {}
    return dict(differences=differences, by_seed=by_seed, by_effect=by_effect,
                mean=fmean(by_seed.values()) if complete else None,
                within_margin=complete and min(*by_seed.values(), *by_effect.values()) > -1.)


def main(root, controls, gpu, workers):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = dict(backbone=UNET, dev=list(DEV), confirmation=list(SEEDS), effects=list(EFFECTS),
                        metric=PROTOCOL, updates=448, batch=2, horizon=1024, generator_rate_factor=2,
                        comparison="Same quadratic critic and initial effective matrices. The challenger trains ordinary unconstrained matrices after initialization.",
                        rule="Complete all three development and five held-out backbones. On the five, require no divergence and less than one point lost on every backbone mean and each effect mean to call the unconstrained critic adequate. This is the previously chosen Cosmos margin. Verify the first original normalized development endpoint by reproducing its RAW and held-out score.",
                        gpu=gpu, source={str(f.relative_to(PRODUCT)): digest(f) for f in (
                            Path(__file__), HERE/"effect_trials.py", HERE/"scalar_critic_normalization.py",
                            HERE/"toy.py", PRODUCT/"lumen_studio/edit_coordinate_critic.py",
                            PRODUCT/"lumen_studio_scoped/training.py")})
        path = root / "protocol.json"
        if path.exists() and read(path) != protocol:
            raise ValueError("Registered U-Net critic trial changed")
        save(path, protocol)
        def checked(path, recipe, seed, effect):
            proof = audit(path, recipe, seed, effect, 448)
            if "score" in proof and proof["model"] != dict(model=UNET, seed=seed, protocol="multi-effect-v1"):
                raise ValueError("The saved fit used a different backbone")
            return proof

        def run(item):
            stage, reference, seed, effect, calibration = item
            recipe = SCALAR_GAIN if calibration else INITIAL_NORM_ONLY
            dest = root / stage / effect / recipe / f"{seed}.json"
            fit(dest, recipe, seed, effect, 448, gpu, backbone=UNET)
            measured = checked(dest, recipe, seed, effect)
            control = reference / effect / "scalar-2x" / dest.name
            while not (control.is_file() or control.with_suffix(".diverged.json").is_file()):
                time.sleep(10)
            stock = checked(control, SCALAR_GAIN, seed, effect)
            if calibration:
                if (measured.get("raw") is None or measured["raw"] != stock.get("raw")
                        or measured["score"] != stock.get("score")):
                    raise ValueError("The normalized U-Net replay differs from its archived result")
                save(root/"replay.json", dict(measured=measured, archived=stock))
            else:
                cell = dict(stock=stock, plain=measured)
                compare_initialization(cell)
                return stage, seed, effect, cell
        dev, fresh = controls/"cycle-unet-rates", controls/"cycle-unet-rate-confirmation"
        tasks = [("control", dev, DEV[0], EFFECTS[0], True)]
        stages = (("development", dev, DEV), ("confirmation", fresh, SEEDS))
        tasks += [(stage, ref, seed, e, False) for stage, ref, seeds in stages for seed in seeds for e in EFFECTS]
        rows = {stage: {str(s): {} for s in seeds} for stage, _, seeds in stages}
        with ThreadPoolExecutor(workers) as pool:
            for result in pool.map(run, tasks):
                if result:
                    stage, seed, effect, cell = result
                    rows[stage][str(seed)][effect] = cell
        save(root/"evidence.json", rows)
        save(root/"decision.json", {stage: compare(cells) for stage, cells in rows.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("controls", type=Path)
    parser.add_argument("--gpu", default=1, type=int, choices=(0, 1))
    parser.add_argument("--workers", default=6, type=int)
    args = parser.parse_args()
    main(args.output, args.controls, args.gpu, args.workers)

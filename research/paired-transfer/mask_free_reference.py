"""Run the selected Anima challenger on the same backbones as the mask-free screen."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from statistics import fmean
import sys
import time

from located_score import PROTOCOL
from located_screen import digest
from mask_free_noise_screen import ARMS, DEV, EFFECTS
from reachability_screen import HERE, launch_fit, read, save

CANDIDATE = "units-noise-only"


def main(folder, screen):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = dict(seeds=list(DEV), effects=list(EFFECTS), arms=[CANDIDATE, *ARMS], score=PROTOCOL,
                        updates=448, question="How do the complete transferred model and the mask-free recipes compare on identical held-out scenes?",
                        source={p.name: digest(p) for p in (Path(__file__), HERE / "effect_trials.py", HERE / "located_score.py")})
        if (folder / "protocol.json").exists() and read(folder / "protocol.json") != protocol:
            raise ValueError("Reference comparison protocol changed")
        save(folder / "protocol.json", protocol)

        def fit(job):
            seed, effect = job
            gpu = (DEV.index(seed) + EFFECTS.index(effect)) % 2
            path = folder / effect / CANDIDATE / f"{seed}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            failed = path.with_suffix(".diverged.json")
            if not path.exists() and not failed.exists():
                args = [sys.executable, "-u", str(HERE / "effect_trials.py"), "--effect", effect, "--seed", str(seed),
                        "--recipe", CANDIDATE, "--extended", "--located", "--steps", "448", "--output", str(path)]
                with path.with_suffix(".log").open("a") as log:
                    launch_fit(args, gpu, dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), log)
            if failed.exists():
                return job, dict(diverged=read(failed))
            q = read(path)
            units = q["response_units"]
            if ((q["seed"], q["effect"], q["recipe"], q["steps"], q["protocol"], q["training_method"]) !=
                    (seed, effect, CANDIDATE, 448, PROTOCOL, "stock-unified_v17")
                    or units["sigma"] != q["actual_sigma"] or units["training_edit_rms"] != units["sigma"]
                    or units["response_scale"] != 1 or q["geometry"]["critic"] != "per-site-quadratic"):
                raise ValueError("Unexpected native challenger")
            raw = path.with_suffix(".weights") / "raw.safetensors"
            if q["archive"][raw.name] != digest(raw):
                raise ValueError("Challenger weights differ from recorded weights")
            return job, dict(score=q["score"], data=q["data_sha256"], sigma=q["actual_sigma"], receipt=digest(path))

        with ThreadPoolExecutor(2) as pool:
            reference = dict(pool.map(fit, [(s, e) for s in DEV for e in EFFECTS]))
        while not (screen / "screen.json").is_file():
            time.sleep(30)
        controls = read(screen / "screen.json")["screen"]
        result = {}
        for seed in DEV:
            block = dict(controls[str(seed)])
            effects = {}
            for effect in EFFECTS:
                ref = reference[seed, effect]
                effects[effect] = ref
                if "diverged" in ref:
                    continue
                for arm in ARMS:
                    other = block[arm]["effects"][effect]
                    if "diverged" in other:
                        continue
                    if (ref["data"] != other["data"] or
                            (arm == "qkvo-native-noise" and ref["sigma"] != other["sigma"])):
                        raise ValueError("Fields or training-derived noise differ on matched inputs")
            block[CANDIDATE] = dict(effects=effects, score=fmean(v["score"] for v in effects.values())
                                    if all("score" in v for v in effects.values()) else None)
            result[str(seed)] = block
        save(folder / "comparison.json", dict(protocol=PROTOCOL, seeds=result, screen_sha256=digest(screen / "screen.json"),
                                               scope="Three development backbones. Five fresh backbones are required for qualification."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("mask_free_screen", type=Path)
    args = parser.parse_args()
    main(args.output.resolve(), args.mask_free_screen.resolve())

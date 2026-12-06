"""Run the pre-registered feature-parity study using the shared toy admission coordinator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys

HERE = Path(__file__).resolve().parent
FAMILIES = ("toy-random-cosmos-one-block", "toy-random-conditional-unet")
AFFINE, EVEN, ODD = ARMS = ("neutral-field-affine", "neutral-field-smooth-even", "neutral-field-matched-odd")
MAG, SIGNED, GATED = EFFECTS = ("field-magnitude", "field-saturating", "field-two-channel-product")
SEEDS = (795079, 796151, 797267)
PILOT = 794003


def rows(pilot):
    if pilot:
        return [(PILOT, f, e, a, 1) for f in FAMILIES for e, a in ((MAG, EVEN), (MAG, ODD), (GATED, EVEN))]
    return [(*entry, 448) for entry in product(SEEDS, FAMILIES, EFFECTS, ARMS)]


def path_for(root, row):
    seed, family, effect, arm, steps = row
    return root / ("pilot" if steps == 1 else "confirmation") / family / effect / arm / f"{seed}.json"


def execute(root, coordinator, reservation):
    # Use the shared coordinator’s exact admission code; child workers always run this checkout.
    sys.path[:0] = [str(coordinator), str(coordinator.parents[1])]
    from guard_local_study import guard
    from local_spectral_transfer import native_headroom
    from reachability_screen import launch_fit
    if os.environ.get("ANIMA_TOY_GPU_RESERVE_MIB") != "10500":
        raise ValueError("Expected agreed shared memory reserve")
    def can_start(gpu, free):
        return guard(reservation, gpu, free) and native_headroom(gpu, free)
    root.mkdir(parents=True, exist_ok=True)
    footprint = [HERE/"EVEN_NEUTRAL_HEAD.md", HERE/"effect_trials.py", HERE/"even_neutral_study.py",
                 HERE/"even_neutral_results.py", HERE.parents[1]/"lumen_studio/shared_displacement.py"]
    spec = {p.name: sha256(p.read_bytes()).hexdigest() for p in footprint}
    frozen = root/"registered-source.json"
    if frozen.exists() and spec != json.loads(frozen.read_text()):
        raise ValueError("Registered sources changed")
    frozen.write_text(json.dumps(spec, indent=2)+"\n")
    def stage(pilot):
        work = Queue()
        for entry in rows(pilot):
            work.put(entry)
        def worker(gpu):
            while True:
                try:
                    row = work.get_nowait()
                except Empty:
                    return
                seed, family, effect, arm, steps = row
                path = path_for(root, row)
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists() or path.with_suffix(".diverged.json").exists():
                    continue
                cmd = [sys.executable, "-u", str(HERE/"effect_trials.py"), "--backbone", family,
                       "--seed", str(seed), "--fit-seed", "1", "--effect", effect, "--recipe", arm,
                       "--steps", str(steps), "--generator-rate-factor", "2", "--training-scenes", "16",
                       "--trajectory-schedule", "studio10", "--extended", "--located", "--output", str(path)]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), ANIMA_TOY_MAX_ACTIVE_FITS=str((3, 7)[gpu]))
                with path.with_suffix(".log").open("a") as log:
                    launch_fit(cmd, gpu, env, log, can_start=can_start)
        with ThreadPoolExecutor(10) as pool:
            jobs = [pool.submit(worker, i) for i in (0,1,1,0,1,1,0,1,1,1)]
            for job in jobs:
                job.result()
        subprocess.run([sys.executable, str(HERE/"even_neutral_results.py"), str(root),
                        "--stage", "pilot" if pilot else "confirmation"], check=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage(True)
        stage(False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("coordinator", type=Path)
    parser.add_argument("reservation", type=Path)
    a = parser.parse_args()
    execute(a.root, a.coordinator, a.reservation)

"""Render a retained regime checkpoint at one or more native gains.

    preview.py <update> <alpha> [<alpha> ...]

Use the saved search panel when available, otherwise the run's watched scenes.
"""

import argparse
from dataclasses import asdict
import fcntl
import math
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parent
sys.path[:0] = [str(CODE), str(CODE.parent / "post-training")]

from lumen_studio.contracts import atomic_json, digest, file_hash
from lumen_studio.study.outputs import Outputs, read
from lumen_studio.paired_profile import study_formulation
from retained import checkpoint

from campaign import PARENT_STUDY, ROOT, open_runtime
from regime import VERSION, loaded


def preview_cases(root, record):
    search = root / "search-scenes.json"
    if search.is_file():
        return read(search)
    spec = root / "spec.json"
    settings = read(spec) if spec.is_file() else {}
    panels = root / "scene-panels-v2.json"
    if panels.is_file():
        settings = read(panels)
    if "watched" in settings and ("search" in settings or "pairs" in record and "status" not in record):
        pairs = {row["case"]: row for row in record.get("pairs", [])}
        return {scene["id"]: dict(prompt=scene["neutral"], seed=scene["seed"],
                                  off=pairs.get(scene["id"], {}).get("off"))
                for scene in settings["watched"]}
    board = read(PARENT_STUDY / "cohort-retest/panels.json")
    return {row["id"]: dict(**row["request"], off=row["off"])
            for row in board["cases"] if row["id"] in board["panels"]["search"]}


def preview(root, step, alphas):
    if step < 1 or not alphas or any(not math.isfinite(a) for a in alphas):
        raise ValueError("Supply a positive update and at least one finite native gain")
    training = root / VERSION if (root / VERSION / "rates").is_dir() else root
    record = checkpoint(root, training, step)
    raw = record["raw"]
    cases = preview_cases(root, record)
    if not cases:
        raise ValueError("No saved scenes to preview")
    for case in cases.values():
        off = case.get("off")
        if off is not None and file_hash(off["path"]) != off["sha256"]:
            raise ValueError("Saved OFF image differs from its receipt")
    directory = root / "preview"
    directory.mkdir(exist_ok=True)
    with (directory / "writer.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ordinary = {} if (root / "comparison.json").is_file() else dict(training_formulation=study_formulation(training))
        rt = open_runtime(**ordinary)
        try:
            out = Outputs(directory, rt, "preview", {})
            off = {key: case.get("off") or asdict(out.image(case["prompt"], case["seed"]))
                   for key, case in cases.items()}
            path = directory / f"{step}.json"
            binding = digest(dict(raw=raw, cases=cases, runtime=rt.identity))
            previous = read(path) if path.exists() else {}
            rows = dict(previous["rows"]) if previous.get("binding") == binding else {}
            with loaded(rt, out, step, raw) as render:
                for alpha in dict.fromkeys(alphas):
                    rows[str(alpha)] = render(cases, alpha)
            if previous and previous.get("binding") != binding:
                atomic_json(directory / "history" / f"{step}-{digest(previous)}.json", previous)
            atomic_json(path, dict(step=step, raw=raw, binding=binding, off=off, rows=rows))
        finally:
            rt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("update", type=int)
    parser.add_argument("alpha", type=float, nargs="+")
    args = parser.parse_args()
    preview(ROOT, args.update, args.alpha)

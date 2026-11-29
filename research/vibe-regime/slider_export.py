"""Publish weights, sidecars, samples and instructions together at the stable slider path."""

import ctypes
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from lumen_studio.contracts import atomic_json, file_hash


def export_slider(root, vibe, raw, alpha, updates, write_samples, result):
    slider = root / "slider"
    stem = re.sub(r"[^\w-]+", "-", vibe).strip("-_").encode()[:180].decode(errors="ignore") or "slider"
    # Resolve the final basename through the caller's Path (Studio supplies its own naming convention).
    weights = slider / (stem + ".safetensors")
    with TemporaryDirectory(dir=root, prefix=".slider-") as temporary:
        staged = Path(temporary) / "bundle"
        staged.mkdir()
        for suffix in (".safetensors", ".engine.json", ".scoped.json"):
            shutil.copyfile(Path(raw["path"]).with_suffix(suffix), staged / weights.with_suffix(suffix).name)
        if file_hash(staged / weights.name) != raw["sha256"]:
            raise ValueError("Exported weights differ from the selected RAW")
        for suffix, pin in ((".engine.json", "sha256"), (".scoped.json", "native_RAW_sha256")):
            sidecar = json.loads((staged / weights.with_suffix(suffix).name).read_bytes())
            if sidecar[pin] != raw["sha256"] or sidecar["completed_steps"] != updates:
                raise ValueError(f"Exported {suffix} differs from the selected RAW or update")
        write_samples(staged / "samples.jpg")
        atomic_json(staged / "use.json", dict(vibe=vibe, alpha=alpha, updates=updates, sampler="ten Euler steps, CFG 1",
                                              strength="one constant alpha at every step", raw_sha256=raw["sha256"]))
        published = dict(result, slider=str(weights))
        atomic_json(staged / "result.json", published)
        if slider.exists():
            # Linux permits exchanging two nonempty directories without a missing or mixed generation.
            libc = ctypes.CDLL(None, use_errno=True)
            archive = root / "previous-sliders"
            archive.mkdir(exist_ok=True)
            if libc.renameat2(-100, os.fsencode(staged), -100, os.fsencode(slider), 2):
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error))
            staged.rename(archive / uuid4().hex)
        else:
            staged.rename(slider)
    # On subsequent exchanges the result link follows the new bundle in the same operation.
    latest = root / "result.json"
    if not latest.is_symlink() or os.readlink(latest) != "slider/result.json":
        tmp = root / (".result-" + uuid4().hex)
        tmp.symlink_to("slider/result.json")
        tmp.replace(latest)
    atomic_json(root / f"result-{updates}.json", published)
    return weights

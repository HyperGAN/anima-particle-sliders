"""Publish weights, sidecars, samples and instructions together at the stable slider path."""

import ctypes
import errno
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from lumen_studio.model_profiles import SamplingProfile
from lumen_studio.contracts import atomic_json, file_hash


def exchange(left, right):
    """One-time atomic migration of a legacy real directory."""
    libc = ctypes.CDLL(None, use_errno=True)
    paths = os.fsencode(left), os.fsencode(right)
    if hasattr(libc, "renameat2"):
        failed = libc.renameat2(-100, paths[0], -100, paths[1], 2)
    elif hasattr(libc, "renamex_np"):
        failed = libc.renamex_np(*paths, 2)  # Darwin RENAME_SWAP
    else:
        raise OSError(errno.ENOTSUP, "Atomic migration of a legacy directory is unavailable", right)
    if failed:
        code = ctypes.get_errno()
        raise OSError(code, f"Atomic migration of the legacy directory failed: {os.strerror(code)}", right)


def publish_link(stable, directory, archive):
    """Switch an immutable generation into view with a single directory-entry replacement."""
    if stable.resolve() == directory.resolve():
        return
    if stable.exists() or stable.is_symlink():
        archive.mkdir(exist_ok=True)
        previous = archive / uuid4().hex
        if not stable.is_symlink():
            previous.symlink_to(os.path.relpath(directory, stable.parent), target_is_directory=True)
            try:
                exchange(previous, stable)
            except OSError:
                previous.unlink()
                raise
            return
        previous.symlink_to(os.path.relpath(stable.resolve(), archive), target_is_directory=True)
    link = stable.with_name("." + stable.name + "-" + uuid4().hex)
    link.symlink_to(os.path.relpath(directory, stable.parent), target_is_directory=True)
    try:
        link.replace(stable)
    finally:
        link.unlink(missing_ok=True)


def expose_targets(root, directory):
    """Expose the target cache used by this fit at the path consumed by Studio distillation."""
    publish_link(root / "targets", directory, root / "previous-targets")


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
        if write_samples is not None:
            write_samples(staged / "samples.jpg")
        sampler = SamplingProfile(**result["sampling"]).label if "sampling" in result else "ten Euler steps, CFG 1"
        instructions = dict(vibe=vibe, alpha=alpha, updates=updates, sampler=sampler,
                            strength="one constant alpha at every step", raw_sha256=raw["sha256"])
        for field in ("strength_mode", "qualification"):
            if field in result:
                instructions[field] = result[field]
        atomic_json(staged / "use.json", instructions)
        published = dict(result, slider=str(weights))
        atomic_json(staged / "result.json", published)
        unchanged = (slider.is_dir() and {f.name for f in slider.iterdir()} == {f.name for f in staged.iterdir()}
                     and all((slider / f.name).is_file() and file_hash(slider / f.name) == file_hash(f)
                             for f in staged.iterdir()))
        if not unchanged:
            generations = root / "slider-generations"
            generations.mkdir(exist_ok=True)
            generation = staged.rename(generations / uuid4().hex)
            try:
                publish_link(slider, generation, root / "previous-sliders")
            except OSError:
                shutil.rmtree(generation)
                raise
    # On subsequent exchanges the result link follows the new bundle in the same operation.
    latest = root / "result.json"
    if not latest.is_symlink() or os.readlink(latest) != "slider/result.json":
        tmp = root / (".result-" + uuid4().hex)
        tmp.symlink_to("slider/result.json")
        tmp.replace(latest)
    atomic_json(root / f"result-{updates}.json", published)
    return weights

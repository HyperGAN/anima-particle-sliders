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
from lumen_studio.contracts import atomic_json, digest, file_hash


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


def pinned_result(result, weights):
    published = dict(result, slider=str(weights))
    if result.get("samples", {}).get("sheet"):
        published["samples"] = dict(result["samples"], sheet=str(weights.parent / "samples.jpg"))
    return published


def repair_history(root):
    # Earlier versioned receipts used slider/ even after its symlink moved.
    # Match the complete old receipt, including its gain and measured samples:
    # two exports can share a RAW and still differ in qualification or strength.
    pending = {}
    for path in root.glob("result-*.json"):
        if path.stem.removeprefix("result-").isdigit():
            old = json.loads(path.read_bytes())
            if Path(old.get("slider", "")).parent == root / "slider":
                pending[digest(old)] = path
    if not pending:
        return
    for archive in ("slider-generations", "previous-sliders"):
        for receipt in (root / archive).glob("*/result.json"):
            old = json.loads(receipt.read_bytes())
            path = pending.get(digest(old))
            if path is None:
                continue
            weights = receipt.parent.resolve() / Path(old["slider"]).name
            expected = old.get("raw", {}).get("sha256")
            if expected and file_hash(weights) != expected:
                raise ValueError(f"Archived weights differ from {path}")
            atomic_json(path, pinned_result(old, weights))
            del pending[digest(old)]
            if not pending:
                return


def pending_generation(root):
    """Read the fully staged generation a stopped publisher intended to activate."""
    marker = root / "pending-slider.json"
    if not marker.is_file():
        return None
    pending = json.loads(marker.read_bytes())
    name = pending["generation"]
    if not re.fullmatch(r"[0-9a-f]{64}", name):
        raise ValueError("Invalid pending slider generation")
    generation = root / "slider-generations" / name
    if ({p.name for p in generation.iterdir()} != set(pending["files"])
            or any(file_hash(generation / key) != pin for key, pin in pending["files"].items())):
        raise ValueError("Pending slider bundle differs from its publication")
    return generation


def activate(root, generation):
    published = json.loads((generation / "result.json").read_bytes())
    atomic_json(root / f"result-{published['updates']}.json", published)
    publish_link(root / "slider", generation, root / "previous-sliders")
    latest = root / "result.json"
    if not latest.is_symlink() or os.readlink(latest) != "slider/result.json":
        tmp = root / (".result-" + uuid4().hex)
        tmp.symlink_to("slider/result.json")
        tmp.replace(latest)
    repair_history(root)
    (root / "pending-slider.json").unlink()


def recover_publication(root):
    generation = pending_generation(root)
    if generation is not None:
        activate(root, generation)


def export_slider(root, vibe, raw, alpha, updates, write_samples, result):
    recover_publication(root)
    if result.get("updates") != updates or result.get("raw") != raw:
        raise ValueError("Publication receipt differs from the selected update or RAW")
    slider = root / "slider"
    stem = re.sub(r"[^\w-]+", "-", vibe).strip("-_").encode()[:180].decode(errors="ignore") or "slider"
    # Resolve the final basename through the caller's Path (Studio supplies its own naming convention).
    weights = slider / (stem + ".safetensors")
    with TemporaryDirectory(dir=root, prefix=".slider-") as temporary:
        staged = Path(temporary) / "bundle"
        staged.mkdir()
        for suffix in (".safetensors", ".engine.json", ".scoped.json"):
            shutil.copyfile(Path(raw["path"]).with_suffix(suffix), staged / weights.with_suffix(suffix).name)
        if "export_v2" in result:
            from lumen_studio.export_v2 import receipt_path, verify_delivery

            shutil.copyfile(receipt_path(raw["path"]), receipt_path(staged / weights.name))
            verify_delivery(staged / weights.name, result, parent=result["training_raw"]["path"])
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
        # Name the bundle before writing paths into its receipt. Repeating a
        # publication after a crash addresses the same immutable generation.
        files = {f.name: file_hash(f) for f in staged.iterdir()}
        generations = root / "slider-generations"
        generations.mkdir(exist_ok=True)
        generation = generations / digest(dict(files=files, result=result))
        published = pinned_result(result, generation / weights.name)
        atomic_json(staged / "result.json", published)
        if generation.exists():
            if ({f.name for f in generation.iterdir()} != {f.name for f in staged.iterdir()}
                    or any(file_hash(generation / name) != sha for name, sha in files.items())
                    or file_hash(generation / "result.json") != file_hash(staged / "result.json")):
                raise ValueError("Existing slider generation differs from its publication")
        else:
            staged.rename(generation)
        files["result.json"] = file_hash(generation / "result.json")
        atomic_json(root / "pending-slider.json", dict(generation=generation.name, files=files))
        activate(root, generation)
    return weights

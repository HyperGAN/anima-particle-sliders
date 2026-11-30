"""Prepare all native denoising positions for the selected Anima runtime."""
from pathlib import Path
import json
import time

import torch

from . import cache
from .contracts import atomic_json, digest
from .dataset import validate_manifest
from .model_profiles import sampling


@torch.no_grad()
def prepare_targets(runtime, manifest, variation, directory, *, resolution=512, progress=None):
    profile = sampling(runtime)
    if profile.mode == "turbo":
        return cache.prepare_targets(runtime, manifest, variation, directory, resolution=resolution, progress=progress)

    from .study.boss_targets import teacher_records

    validate_manifest(manifest)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    identity = dict(model=runtime.identity, manifest_sha256=manifest["sha256"], split=manifest["split"],
                    variation=variation, resolution=resolution, steps=profile.steps, cfg=profile.cfg,
                    layout="both-trajectories/all-positions/full-velocity/shared-state-v1")
    fingerprint = digest(identity)
    identity_path = directory / "identity.json"
    with cache._cache_lock(directory):
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            raise ValueError("Cache settings or provenance changed")
        atomic_json(identity_path, identity)
    index_path = directory / "index.json"
    indexed = {s["path"]: s["sha256"] for s in json.loads(index_path.read_text())["shards"]} if index_path.exists() else {}
    cases = [(row, seed) for row in manifest["rows"] if row["variation"] == variation for seed in row["seeds"]]
    shards = []
    started = time.monotonic()
    with runtime.mixer.scales({}):
        for row, seed in cases:
            path = directory / f"{row['id']}-{seed}.pt"
            existing = cache._cached_tensor(path, indexed.get(path.name))
            if existing is None:
                neutral = runtime.encode(row["neutral"])
                positive = runtime.encode(row["positive"])
                records = teacher_records(runtime, neutral, positive, seed, resolution=resolution)
                data = dict(fingerprint=fingerprint, row=row, seed=seed, records=records,
                            embedding=neutral.cpu(), positive_embedding=positive.cpu())
                sha = cache._save_cached_tensor(path, data, indexed.get(path.name))
            else:
                data, sha = existing
                if data["fingerprint"] != fingerprint or data["row"] != row or data["seed"] != seed:
                    raise ValueError(f"Invalid cached teacher shard {path.name}")
            if len(data["records"]) != 2 * profile.steps:
                raise ValueError(f"Incomplete teacher trajectories in {path.name}")
            shards.append(dict(path=path.name, sha256=sha, count=2 * profile.steps, row=row["id"], seed=seed))
            if progress:
                progress(len(shards), len(cases))
    index = dict(identity=identity, input_fingerprint=fingerprint, shards=shards,
                 fingerprint=digest(dict(input=fingerprint, shards=shards)), elapsed_seconds=time.monotonic() - started,
                 storage_bytes=sum((directory / s["path"]).stat().st_size for s in shards))
    atomic_json(index_path, index)
    return index

"""Expose a scene-balanced prefix of the exact native toy teacher shards to training."""
import os

from lumen_studio.cache import TargetCache
from lumen_studio.contracts import atomic_json, digest


def select_teachers(source, destination, count, families):
    index = source.index
    shards = index["shards"]
    if len(shards) != 64 or count != 16 or len(families) != len(shards):
        raise ValueError("The small-teacher trial expects sixteen of the original sixty-four scenes")
    family_counts = families[:count].bincount(minlength=4).tolist()
    if family_counts != [4] * 4:
        raise ValueError("The selected teachers are unbalanced by scene family")
    selected = shards[:count]
    if [s["path"] for s in selected] != [f"scene-{i}.pt" for i in range(count)]:
        raise ValueError("The original training-shard order changed")
    selection = dict(source_cache=index["fingerprint"], source_scenes=len(shards), exposed_scenes=count,
                     exposed_rows=sum(s["count"] for s in selected), family_counts=family_counts)
    destination.mkdir()
    for shard in selected:
        os.link(source.directory / shard["path"], destination / shard["path"])
    fingerprint = digest(dict(input=index["input_fingerprint"], shards=selected))
    atomic_json(destination / "index.json", dict(index, shards=selected, fingerprint=fingerprint, selection=selection))
    return TargetCache(destination, verify=True), selection

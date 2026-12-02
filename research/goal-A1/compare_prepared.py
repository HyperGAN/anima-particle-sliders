"""Compare a requalified Anima teacher cache to an archived run, including field bytes."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def read(path):
    return json.loads(path.read_bytes())


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor_pin(value):
    raw = value.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
    return [str(value.dtype), list(value.shape), hashlib.sha256(raw).hexdigest()]


def field_pin(record):
    payload = {
        name: tensor_pin(value) if isinstance(value, torch.Tensor) else value
        for name, value in record.items()
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def image_pin(record):
    path = Path(record["path"])
    if file_sha(path) != record["sha256"] or path.stat().st_size != record["bytes"]:
        raise ValueError(f"Changed image {path}")
    return record["sha256"]


def inventory(run, target_name):
    manifest = read(run / "manifest.json")
    validation = read(run / "validation.json")
    target = run / "frozen" / target_name
    index = read(target / "index.json")
    if index["identity"]["manifest_sha256"] != manifest["sha256"]:
        raise ValueError("Target and manifest fingerprints disagree")
    teachers = {}
    for row in manifest["rows"]:
        select = row["selection"]
        teachers[row["id"]] = {
            k: image_pin(select[k]["output"]) for k in ("neutral", "positive")
        }
    panels = {
        group: {
            (case["prompt"], case["seed"]): image_pin(case["off"]["output"])
            for case in rows
        }
        for group, rows in validation.items()
    }
    shards = {}
    for shard in index["shards"]:
        path = target / shard["path"]
        if file_sha(path) != shard["sha256"]:
            raise ValueError(f"Changed frozen shard {path}")
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if (obj["row"]["id"], obj["seed"], len(obj["records"])) != (
            shard["row"],
            shard["seed"],
            shard["count"],
        ):
            raise ValueError("Index and frozen shard rows disagree")
        shards[(shard["row"], shard["seed"])] = {
            "file": shard["sha256"],
            "embedding": [
                tensor_pin(obj[k]) for k in ("embedding", "positive_embedding")
            ],
            "records": [field_pin(rec) for rec in obj["records"]],
        }
    return {
        "model": index["identity"]["model"],
        "manifest": manifest["sha256"],
        "fingerprint": index["fingerprint"],
        "teachers": teachers,
        "panels": panels,
        "shards": shards,
    }


def compare(archive, current, target_name="targets"):
    old, new = inventory(archive, target_name), inventory(current, target_name)
    panels = {}
    for group, rows in new["panels"].items():
        before = old["panels"][group]
        panels[group] = [
            {
                "seed": seed,
                "sha256": pin,
                "same_archive_off": pin == before.get((prompt, seed)),
            }
            for (prompt, seed), pin in rows.items()
        ]
    fields = []
    for (row, seed), shard in new["shards"].items():
        previous = old["shards"].get((row, seed))
        prior = previous["records"] if previous else []
        fields.append(
            dict(
                row=row,
                seed=seed,
                archive_records=len(prior),
                current_records=len(shard["records"]),
                identical_records=sum(a == b for a, b in zip(shard["records"], prior)),
                identical_embeddings=bool(
                    previous and shard["embedding"] == previous["embedding"]
                ),
                archive_shard=previous["file"] if previous else None,
                current_shard=shard["file"],
                current_teacher=new["teachers"][row],
                same_teacher_images=new["teachers"][row] == old["teachers"].get(row),
            )
        )
    return dict(
        archive={k: old[k] for k in ("model", "manifest", "fingerprint")},
        current={k: new[k] for k in ("model", "manifest", "fingerprint")},
        archive_teacher_count=len(old["teachers"]),
        current_teacher_count=len(new["teachers"]),
        panels=panels,
        shards=fields,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument(
        "--target", choices=("targets", "boss-targets"), default="targets"
    )
    args = parser.parse_args()
    print(json.dumps(compare(args.archive, args.current, args.target), indent=2))

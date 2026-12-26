"""Calibrate a separate Anima delivery after the final optimizer checkpoint."""

import json
import os
import re
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from particle_sliders.export_v2 import EXPORT_V2, RAW, example_weights, verify_receipt, write_receipt

from .contracts import atomic_json, digest, file_hash


SCHEMA = "anima-paired-up-v2-1"
EXPORT_FIELDS = ("training_raw", "export_v2")
LIMIT = 32


def export_policy(root, *, historical=False):
    """Freeze the policy for a new training run. Existing unmarked runs retain their original law."""
    path = root / "export-policy.json"
    requested = os.environ.get("ANIMA_EXPORT_POLICY")
    if requested is not None and requested not in (RAW, EXPORT_V2):
        raise ValueError("ANIMA_EXPORT_POLICY must be raw or paired-up-v2")
    if path.is_file():
        saved = json.loads(path.read_bytes())
        if (saved.get("schema") != SCHEMA or saved.get("policy") not in (RAW, EXPORT_V2)
                or requested is not None and requested != saved["policy"]):
            raise ValueError("The export policy changed under this run")
        return saved["policy"]
    if historical:
        if requested == EXPORT_V2:
            raise ValueError("Start a fresh run to calibrate an existing unmarked study")
        return RAW
    policy = requested or EXPORT_V2
    atomic_json(path, dict(schema=SCHEMA, policy=policy))
    return policy


def receipt_path(weights):
    return Path(str(weights) + ".export-v2.json")


def export_fields(record):
    return {key: record[key] for key in EXPORT_FIELDS if key in record}


def _pin(path):
    return dict(bytes=path.stat().st_size, sha256=file_hash(path))


def _artifact(record):
    return {key: record[key] for key in ("bytes", "sha256")}


def _sides(path):
    return {ext: json.loads(path.with_suffix("." + ext + ".json").read_bytes()) for ext in ("engine", "scoped")}


def _derived_sides(sides, receipt):
    evidence = digest(receipt)
    return dict(engine=dict(sides["engine"], sha256=receipt["sha256"], export_v2_sha256=evidence),
                scoped=dict(sides["scoped"], native_RAW_sha256=receipt["sha256"], export_v2_sha256=evidence))


def _inputs(raw, sides):
    scoped = sides["scoped"]
    return dict(anima_schema=SCHEMA, training_raw=_artifact(raw), parent_sidecars_sha256=digest(sides),
                step=scoped["completed_steps"], cache_fingerprint=scoped["cache_identity"]["index"]["fingerprint"])


def _check_tensors(parent, child, status):
    """Reject changes to the router, bank, down projections or any metadata."""
    import torch
    from safetensors import safe_open

    with safe_open(str(parent), framework="pt", device="cpu") as before, \
            safe_open(str(child), framework="pt", device="cpu") as after:
        if before.keys() != after.keys() or before.metadata() != after.metadata():
            raise ValueError("Anima calibration changed the tensor schema or training header")
        changed = False
        for name in before.keys():
            a, b = before.get_tensor(name), after.get_tensor(name)
            if a.shape != b.shape or a.dtype != b.dtype or not torch.isfinite(b).all():
                raise ValueError(f"Invalid calibrated tensor {name}")
            if not torch.equal(a, b):
                if not re.fullmatch(r"branches\.\d+\.up\.weight", name):
                    raise ValueError(f"Calibration modified a non-output projection {name}")
                changed = True
        if changed != (status == "calibrated"):
            raise ValueError("Calibration status differs from the exported projections")


def verify_delivery(path, result, *, parent=None):
    """Verify the native teacher used for inference, publication and distillation.

    A portable bundle can be checked alone. When the committed training files
    are present, also verify their exact parentage and non-output tensors.
    """
    path = Path(path)
    evidence = result.get("export_v2")
    if evidence is None:
        if ("export_v2" in result or "training_raw" in result or receipt_path(path).exists()
                or any(side.is_file() and "export_v2_sha256" in json.loads(side.read_bytes())
                       for side in (path.with_suffix(".engine.json"), path.with_suffix(".scoped.json")))):
            raise ValueError("Missing Anima calibration evidence")
        return {}
    raw, training = result["raw"], result["training_raw"]
    if (receipt_path(path).is_symlink() or evidence != verify_receipt(path, policy=EXPORT_V2)
            or evidence.get("anima_schema") != SCHEMA
            or evidence["status"] not in ("calibrated", "identity")
            or evidence["sha256"] != raw["sha256"] or path.stat().st_size != raw["bytes"]
            or evidence["training_raw"] != _artifact(training)
            or (evidence["status"] == "identity") != (_artifact(raw) == _artifact(training))):
        raise ValueError("Anima teacher differs from its export receipt")
    sides = _sides(path)
    for kind, field in (("engine", "sha256"), ("scoped", "native_RAW_sha256")):
        if (sides[kind][field] != raw["sha256"] or sides[kind].get("export_v2_sha256") != digest(evidence)
                or sides[kind]["completed_steps"] != evidence["step"]):
            raise ValueError("Anima export sidecars differ from the calibrated teacher")
    if sides["scoped"]["cache_identity"]["index"]["fingerprint"] != evidence["cache_fingerprint"]:
        raise ValueError("Anima teacher calibration used a different training cache")
    if parent is not None:
        parent = Path(parent)
        original = _sides(parent)
        if (_pin(parent) != evidence["training_raw"] or digest(original) != evidence["parent_sidecars_sha256"]
                or sides != _derived_sides(original, evidence)):
            raise ValueError("Calibrated teacher differs from its training checkpoint")
        _check_tensors(parent, path, evidence["status"])
    return dict(teacher_export_policy=EXPORT_V2, teacher_export_status=evidence["status"],
                teacher_training_sha256=training["sha256"], teacher_export_sha256=digest(evidence))


def retained_delivery_path(root, result):
    """Resolve the current run's copy without following an ancestor's recorded path."""
    fields = ("anima_schema", "training_raw", "parent_sidecars_sha256", "step", "cache_fingerprint")
    inputs = {key: result["export_v2"][key] for key in fields}
    return root / "calibrated" / digest(inputs) / "teacher.safetensors"


def verify_retained_delivery(root, path, result, *, parent):
    """Match a comparison's publication to the original calibration and optimizer RAW."""
    marker = root / "export-policy.json"
    if (marker.is_symlink() or not marker.is_file()
            or json.loads(marker.read_bytes()) != dict(schema=SCHEMA, policy=EXPORT_V2)):
        raise ValueError("The retained export policy differs from this comparison")
    parent = Path(parent)
    inputs = _inputs(result["training_raw"], _sides(parent))
    retained = retained_delivery_path(root, result)
    for file in (retained, receipt_path(retained), retained.with_suffix(".engine.json"),
                 retained.with_suffix(".scoped.json")):
        if not file.is_file() or file.resolve() != file.absolute():
            raise ValueError("Missing or external retained calibration")
    if (_pin(retained) != _artifact(result["raw"]) or _sides(retained) != _sides(Path(path))
            or receipt_path(retained).read_bytes() != receipt_path(path).read_bytes()
            or any(result["export_v2"].get(key) != value for key, value in inputs.items())):
        raise ValueError("Published teacher or receipt differs from the retained calibration")
    return verify_delivery(path, result, parent=parent)


def _states(cache):
    """Round-robin scene/seed coverage on the neutral path, in native step coordinates."""
    identity = cache.index["identity"]
    steps = identity["steps"]
    if identity["split"] != "train" or type(steps) is not int or steps < 2:
        raise ValueError("Calibration requires a native training cache")
    positions = list(dict.fromkeys(round(i * (steps - 1) / 9) for i in (0, 2, 3, 5, 8)))
    shards = cache.index["shards"]
    if not shards or any(shard["count"] != 2 * steps for shard in shards):
        raise ValueError("Expected both complete native trajectories")
    # Bound memory independently of model depth, number of steps and case count.
    for i in range(min(LIMIT, len(shards) * len(positions))):
        cycle, slot = divmod(i, len(shards))
        shard = slot if len(shards) <= LIMIT else round(slot * (len(shards) - 1) / (LIMIT - 1))
        pos = positions[(cycle + slot) % len(positions)]
        index = shard * 2 * steps + pos
        row = cache[index]
        if row["trajectory"] != "neutral" or row.get("step_index", row.get("position")) != pos:
            raise ValueError("Calibration state differs from its native trajectory")
        yield index, row


def _examples(runtime, states):
    from particle_sliders.isolation import CalibrationExample

    def example(row):
        prompt = " ".join(row["row"]["neutral"].casefold().split())
        if not prompt:
            raise ValueError("Missing neutral calibration prompt")
        latent = row["latent"].to(runtime.device)
        embedding = row["embedding"].to(runtime.device)
        return CalibrationExample(group=digest(prompt), neutral=row["neutral"].to(runtime.device),
                                  target=row["positive"].to(runtime.device),
                                  predict=lambda: runtime.predict(latent, row["timestep"], embedding))
    return [example(row) for _, row in states]


def calibrated_raw(root, runtime, cache, raw, *, policy):
    """Materialize one new immutable native file. Never touch the training RAW or FULL."""
    if policy == RAW:
        return dict(raw=raw)
    if policy != EXPORT_V2:
        raise ValueError("Unknown Anima delivery policy")
    from lumen_studio_scoped import open_inference
    from lumen_studio_scoped.training import Checkpoint, _read_parent

    parent = Path(raw["path"])
    pin = Checkpoint(**raw)
    _read_parent(pin, runtime.identity)
    sides = _sides(parent)
    scoped = sides["scoped"]
    if receipt_path(parent).exists() or any("export_v2_sha256" in doc for doc in sides.values()):
        raise ValueError("Cannot calibrate an already calibrated teacher")
    if (cache.index["identity"]["model"] != runtime.identity
            or scoped["cache_identity"]["index"] != cache.index):
        raise ValueError("Calibration requires the checkpoint's own training targets")
    inputs = _inputs(raw, sides)
    directory = root / "calibrated" / digest(inputs)
    output = directory / "teacher.safetensors"
    if not directory.exists():
        states = list(_states(cache))
        directory.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=directory.parent) as temp:
            staged = Path(temp) / "bundle"
            staged.mkdir()
            child = staged / output.name
            owner = open_inference(runtime, cache.index["identity"]["variation"], raw=pin,
                                   owner_admission=lambda r: r["RAW"] == raw and r["model_identity"] == runtime.identity)
            try:
                adapter = owner.adapter
                adapter.eval().requires_grad_(False)
                with owner.scaled(1.), example_weights(adapter, _examples(runtime, states), policy=policy,
                                                       max_examples=LIMIT) as report:
                    if report["status"] == "identity":
                        copyfile(parent, child)
                    elif report["status"] == "calibrated":
                        meta = owner.native_metadata
                        adapter.export(child, model_identity=meta["model_identity"], normalization=meta["normalization"],
                                       manifest_hash=meta["manifest_sha256"], step=meta["step"])
                    else:
                        raise ValueError("Unexpected native calibration status")
            finally:
                owner.close()
            write_receipt(child, dict(report, **inputs, state_indices=[index for index, _ in states]))
            record = verify_receipt(child, policy=policy)
            for kind, doc in _derived_sides(sides, record).items():
                atomic_json(child.with_suffix(f".{kind}.json"), doc)
            verify_delivery(child, dict(raw=_pin(child), training_raw=raw, export_v2=record), parent=parent)
            staged.rename(directory)
    evidence = json.loads(receipt_path(output).read_bytes())
    if any(evidence.get(key) != value for key, value in inputs.items()):
        raise ValueError("Saved calibration does not belong to this training checkpoint")
    result = dict(raw=dict(path=str(output), bytes=output.stat().st_size, sha256=evidence["sha256"]),
                  training_raw=raw, export_v2=evidence)
    verify_delivery(output, result, parent=parent)
    return result

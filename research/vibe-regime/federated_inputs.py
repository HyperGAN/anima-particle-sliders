"""Freeze a completed, trusted Turbo study for fresh ordinary Joint2 arms.

The source stays in place. Its teacher paths are part of the native target
identity. A frozen directory contains only pins and the measured OFF cases.
No optimizer, provider configuration or prior selection enters a fresh arm.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace

from lumen_studio.contracts import atomic_json, digest, file_hash
from lumen_studio.federated import verify_native_raw
from lumen_studio.joint_critic import JOINT2, JOINT_SIGMA
from lumen_studio.model_profiles import TURBO, TURBO_MODEL
from lumen_studio.paired_profile import DEFAULT_FORMULATION
from lumen_studio.study import scene_questions
from lumen_studio.study.boss_targets import BLENDED_SCENE_METHOD, SCENE_METHOD, add_boss_scenes
from lumen_studio_scoped.training import source_identity

SCHEMA = "anima-federated-inputs-v1"
REGENERATE = ("The model or cache belongs to a different training environment. Regenerate targets "
              "once from the original teachers in a current native Turbo fit. Keep the old cache intact.")
PANELS = ("search", "confirmation", "ranking")


def _read(path):
    return json.loads(path.read_bytes())


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _image(ref, prompt, seed, model):
    path = Path(ref["path"])
    _require(path.is_absolute() and path.is_file() and file_hash(path) == ref["sha256"],
             "Missing or changed teacher or OFF image")
    record = dict(path=str(path), bytes=path.stat().st_size, sha256=ref["sha256"])
    identity = dict(prompt=prompt, seed=seed, runtime=model, size=512, sampler=TURBO.label,
                    raw=None, variation=None, gains=None)
    _require(_read(path.with_name("render.json")) == dict(identity=identity, image=record)
             and ref in (record, dict(path=record["path"], sha256=record["sha256"])),
             "Image differs from the saved Turbo prompt, seed or runtime")


def _panels(source, result, spec, model, questions, provider, kept):
    """Resolve the exact reservation for the published RAW and strength."""
    root = source / "verification" / str(result["updates"])
    panels = {}
    occupied = {row["id"] for group in ("teaching", "watched") for row in spec[group]} | set(kept)
    seen = {row[side + "_image"]["sha256"] for row in kept.values() for side in ("neutral", "positive")}
    for group in PANELS:
        scenes = spec[group]
        if group == "search":
            cases = _read(source / "search-scenes.json")
            off = result["samples"]["off"]
        else:
            binding = digest(dict(protocol="matched-panel-v1", group=group, scenes=scenes,
                                  raw=result["raw"]["sha256"], runtime=model, alpha=result["alpha"],
                                  questions=questions, provider=provider))
            reservation = _read(root / "cases" / group / f"{binding}.json")
            cases = reservation["cases"]
            _require(reservation == dict(binding=binding, cases=cases, cases_sha256=digest(cases)),
                     "Held-out OFF reservation differs from its receipt")
            off = result[group]["off"]
        _require(cases and list(cases) == [scene["id"] for scene in scenes]
                 and off == {key: case["off"] for key, case in cases.items()},
                 "Held-out scenes differ from the published evaluation")
        for scene in scenes:
            name = scene["id"]
            case = cases[name]
            pin = case["off"]
            _require(name not in occupied and pin["sha256"] not in seen, "Panels must be disjoint")
            occupied.add(name)
            seen.add(pin["sha256"])
            baseline = case["baseline"]
            _require(set(case) == {"prompt", "seed", "framing", "off", "baseline"}
                     and case["framing"] == scene["framing"] and type(case["seed"]) is int
                     and set(baseline) == {"structure", "effect", "broken"}
                     and baseline["structure"] == "pass" and 0 <= baseline["effect"] <= .35
                     and 0 <= baseline["broken"] <= .5, "Invalid OFF baseline")
            _image(pin, case["prompt"], case["seed"], model)
            panels[name] = case
    return panels


def _targets(directory, model, spec, teachers):
    index = _read(directory / "index.json")
    identity, shards = index["identity"], index["shards"]
    _require(identity["model"] == model, REGENERATE)
    kept = teachers["kept"]
    _require(kept and teachers["selection"]["teaching"] == digest(spec["teaching"])
             and teachers["selection"]["limit"] == len(kept)
             and [shard["row"] for shard in shards] == list(kept),
             "Teacher selection or row order differs from the target cache")
    for shard in shards:
        name = shard["row"]
        pair = kept[name]
        seed = pair["seed"]
        _require(type(seed) is int and Path(name).name == name
                 and shard["path"] == f"{name}-{seed}.pt" and shard["seed"] == seed
                 and shard["count"] == 2 * TURBO.steps and not (directory / shard["path"]).is_symlink(),
                 "Invalid target shard name, seed or row count")
        for side in ("neutral", "positive"):
            _image(pair[f"{side}_image"], pair[side], seed, model)
    fingerprint = digest(identity)
    _require(index["input_fingerprint"] == fingerprint
             and index["fingerprint"] == digest(dict(input=fingerprint, shards=shards)),
             "Target manifest fingerprint differs")
    # Reuse the native existing-cache admission. This reconstructs the exact
    # scene and teacher identity and verifies each shard through TargetCache.
    method = identity["field_recipe"]["method"]
    _require(method in (SCENE_METHOD, BLENDED_SCENE_METHOD), "Expected whole-scene targets")
    variation = "vibe-" + digest(dict(vibe=spec["vibe"], kept=sorted(kept)))[:16]
    cache = add_boss_scenes(SimpleNamespace(identity=model, sampling=TURBO), None, directory,
                            kept, variation=variation, whole_scene=True, scene_method=method)
    _require(cache.index == index, "Target index changed during admission")
    for i, shard in enumerate(shards):
        row = cache[i * shard["count"]]
        pair = kept[shard["row"]]
        _require(row["seed"] == pair["seed"] and row["row"]["id"] == shard["row"]
                 and all(row["row"][side] == pair[side] for side in ("neutral", "positive")),
                 "Target shard contains a different teacher")
    return index


def _fit(training, source, model, result, budget, index):
    rates, updates, horizon = budget["rates"], budget["updates"], budget["horizon"]
    _require(type(updates) is int and type(horizon) is int and 1 <= updates <= horizon
             and updates == result["step"] == result["updates"] and rates == result["rates"]
             and set(rates) == {"g", "d", "particle"}
             and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in rates.values()),
             "Invalid native rates or update budget")
    arm = training / "rates" / digest(rates)[:20]
    cursor = _read(arm / "cursor.json")
    raw = result["raw"]
    _require(cursor == _read(arm / "updates" / f"{updates:06d}.json") and cursor["step"] == updates
             and cursor["raw"] == raw
             and all(math.isclose(cursor["rates"][key], v, rel_tol=1e-12) for key, v in rates.items()),
             "Published RAW or rates differ from the committed update")
    path = Path(result["slider"])
    _require(path.parent.resolve(strict=True) == (source / "slider").resolve(strict=True)
             and path.suffix == ".safetensors" and not path.is_symlink(), "Unexpected native release")
    native = verify_native_raw(path, sha256=raw["sha256"], size_bytes=raw["bytes"], model_identity=model)
    options = native["options"]
    expected = dict(architecture=JOINT2, preset="unified_v17", seed=1, total_steps=horizon,
                    batch_size=2, sigma=JOINT_SIGMA, response_scale=1., ema_decay=None,
                    variation=index["identity"]["variation"],
                    learning_rates=dict(lr=rates["g"], d_lr_mult=rates["d"] / rates["g"],
                                        prior_lr_mult=rates["particle"] / rates["g"]))
    _require(native["completed_steps"] == updates and native["cache_fingerprint"] == index["fingerprint"]
             and native["sources"] == source_identity(JOINT2) and type(options["seed"]) is int
             and all(options[key] == value for key, value in expected.items()),
             "Native source, seed, cache, recipe, rates or schedule horizon differs")
    return dict(seed=options["seed"], rates=rates, updates=updates, horizon=horizon,
                release=digest(native), cursor=digest(cursor))


def _capture(source, model):
    source = source.resolve(strict=True)
    training = source / "matched-scene-v2"
    if not (training / "targets/index.json").is_file():
        training = source
    result = _read(source / "result.json")
    _require(type(result["updates"]) is int and not (source / "pending-slider.json").exists(),
             "Expected a completed native study")
    choice = f"regime-rates-{result['updates']}.json"
    # Read each file to be bound once, retaining exactly the bytes we verified.
    documents = {name: (source / name).read_bytes() for name in (
        "spec.json", "teachers.json", "training-model.json", "decision-provider.json", "scene-questions.json")}
    for name in ("training-formulation.json", choice):
        documents[name] = (training / name).read_bytes()
    inputs = {name: json.loads(raw) for name, raw in documents.items()}
    _require(model["model"] == TURBO_MODEL and model["identity_schema"] == "portable-model-v1"
             and all(re.fullmatch("[0-9a-f]{64}", model[key])
                     for key in ("sha256", "runtime_sha256", "environment_sha256"))
             and inputs["training-model.json"] == model, REGENERATE)
    _require(inputs["training-formulation.json"] == dict(schema=1, formulation=DEFAULT_FORMULATION),
             "An ordinary native Joint2 study is required")
    provider, questions = inputs["decision-provider.json"], inputs["scene-questions.json"]
    _require(set(provider) == {"provider", "settings"} and re.fullmatch("[0-9a-f]{64}", provider["settings"])
             and re.fullmatch(r"[\w.]+", provider["provider"]), "Expected a safe provider identity")
    spec, teachers, vibe = inputs["spec.json"], inputs["teachers.json"], result["vibe"]
    _require(isinstance(vibe, str) and vibe.strip() and vibe == spec["vibe"] == teachers["vibe"]
             and result["teachers"] == len(teachers["kept"]) and questions == scene_questions.build(vibe),
             "Phrase, teacher count or scoring questions changed")
    targets = training / "targets"
    index = _targets(targets, model, spec, teachers)
    fit = _fit(training, source, model, result, inputs[choice], index)
    panels = _panels(source, result, spec, model, questions, provider, teachers["kept"])
    files = {name: hashlib.sha256(data).hexdigest() for name, data in documents.items()}
    files["targets/index.json"] = file_hash(targets / "index.json")
    manifest = dict(schema=SCHEMA, source=str(source), model=model, provider=provider, vibe=vibe,
                    formulation=DEFAULT_FORMULATION, fingerprint=index["fingerprint"],
                    manifest_sha256=index["identity"]["manifest_sha256"], panels_sha256=digest(panels),
                    files=files, result=digest(result), **fit)
    return dict(manifest, digest=digest(manifest)), panels, documents, targets.resolve()


def prepare(source: Path, directory: Path, model_identity: dict) -> dict:
    """Pin one completed study. Keep its original files accessible until all arms finish."""
    manifest, panels, _, _ = _capture(source, model_identity)
    directory.mkdir(mode=0o700, parents=True)
    atomic_json(directory / "comparison-panels.json", panels)
    atomic_json(directory / "manifest.json", manifest)
    return manifest


def _verified(directory, model):
    info = directory.stat()
    _require(not directory.is_symlink() and info.st_uid == os.getuid() and not info.st_mode & 0o077,
             "Expected a private frozen input directory")
    saved = _read(directory / "manifest.json")
    checksum = saved.pop("digest")
    _require(saved["schema"] == SCHEMA and checksum == digest(saved), "Frozen manifest checksum differs")
    snapshot = _capture(Path(saved["source"]), model)
    manifest, panels, _, _ = snapshot
    _require(checksum == manifest["digest"] and _read(directory / "comparison-panels.json") == panels,
             "Frozen study inputs have changed")
    return snapshot


def verify(directory: Path, model_identity: dict) -> dict:
    """Check every source pin and the saved manifest against the selected model."""
    return _verified(directory, model_identity)[0]


def verified_panels(root: Path, result: dict, manifest: dict) -> dict:
    """Check that a completed comparison arm evaluated the same held-out cases."""
    for name in ("spec.json", "teachers.json", "scene-questions.json", "decision-provider.json",
                 "training-model.json"):
        _require(file_hash(root / name) == manifest["files"][name], "Comparison arm inputs changed")
    panels = _panels(root, result, _read(root / "spec.json"), manifest["model"],
                     _read(root / "scene-questions.json"), manifest["provider"],
                     _read(root / "teachers.json")["kept"])
    _require(digest(panels) == manifest["panels_sha256"], "Held-out cases differ from the frozen study")
    return panels


def bind(directory: Path, root: Path, model_identity: dict) -> dict:
    """Bind a fresh ordinary study, returning the OFF cases for regime.run(panels=...)."""
    _, panels, documents, targets = _verified(directory, model_identity)
    reserved = set(documents) | {"rates", "targets", "matched-scene-v2", "images", "readings", "verification",
                                 "slider", "slider-generations", "result.json", "pending-slider.json",
                                 "search-scenes.json", "data-config.json", "comparison.json"}
    _require(not root.is_symlink() and root.is_dir()
             and all(p.name not in reserved and not p.name.startswith("regime-rates-") for p in root.iterdir()),
             "A fresh comparison arm without training state is required")
    for name, data in documents.items():
        with (root / name).open("xb") as stream:
            stream.write(data)
    (root / "targets").symlink_to(targets, target_is_directory=True)
    return panels

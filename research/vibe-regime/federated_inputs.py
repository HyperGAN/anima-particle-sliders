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
from dataclasses import asdict
from pathlib import Path
import re
from types import SimpleNamespace

from lumen_studio.contracts import atomic_json, digest, file_hash
from lumen_studio.federated import verify_native_raw
from lumen_studio.joint_critic import JOINT2, JOINT_SIGMA
from lumen_studio.model_profiles import TURBO, TURBO_MODEL
from lumen_studio.paired_profile import DEFAULT_FORMULATION
from lumen_studio.provenance import checkpoint_identity_accepted
from lumen_studio.study import scene_questions
from lumen_studio.study import directional_edits as edits
from lumen_studio.study.boss_targets import BLENDED_SCENE_METHOD, SCENE_METHOD, add_boss_scenes
from lumen_studio_scoped.training import source_identity

SCHEMA = "anima-federated-inputs-v1"
REGENERATE = ("The model or cache belongs to a different training environment. Regenerate targets "
              "once from the original teachers in a current native Turbo fit. Keep the old cache intact.")
PANELS = ("search", "confirmation", "ranking")


def _read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError as exc:
        raise ValueError(f"Missing native study evidence at {path}") from exc


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _public_fields(pairs):
    """Only ordinary study inputs may pass through to a new arm."""
    data = dict(pairs)
    _require(len(data) == len(pairs), "Duplicate study input field")
    private = {"authorization", "password", "secret", "api_key", "apikey", "access_token",
               "token", "training_provider"}
    _require(not private.intersection(k.lower().replace("-", "_") for k in data),
             "Unexpected private settings in training inputs")
    return data


def _image(ref, prompt, seed, model, *, teacher=False, result=None):
    path = Path(ref["path"])
    _require(path.is_absolute() and path.is_file() and file_hash(path) == ref["sha256"],
             "Missing or changed teacher or evaluation image")
    record = dict(path=str(path), bytes=path.stat().st_size, sha256=ref["sha256"])
    render = _read(path.with_name("render.json"))
    # A native refit can keep images from a compatible archived renderer.
    # Its targets and every evaluation case must still be current.
    recorded = render["identity"]["runtime"]
    if teacher:
        _require(recorded["sha256"] == model["sha256"] and checkpoint_identity_accepted(recorded, model),
                 "Teacher image belongs to a different model")
    identity = dict(prompt=prompt, seed=seed, runtime=recorded if teacher else model, size=512, sampler=TURBO.label,
                    raw=None, variation=None, gains=None)
    if result is not None:
        identity.update(raw=result["raw"]["sha256"], variation=f"regime-{result['updates']}",
                        gains=[result["alpha"]] * TURBO.steps)
    _require(digest(render) == digest(dict(identity=identity, image=record))
             and (ref == record or teacher and ref == dict(path=record["path"], sha256=record["sha256"])),
             "Image differs from the saved Turbo prompt, seed or runtime")
    return digest(render)


def _measurement(root, group, result, binding, cases):
    """Reconcile the published measurement with both native verification records."""
    measured = result[group]
    _require(measured["status"] in ("pass", "fail", "unmeasured")
             and (result.get("qualification", {}).get("status") != "passed" or measured["status"] == "pass"),
             f"Held-out {group} status disagrees with native qualification")
    _require(list(measured["rows"]) == list(measured["off"]) == list(cases),
             f"Held-out {group} row order differs from the reservation")
    expected = digest(dict(measured, binding=binding, measurement_sha256=digest(measured),
                           raw=result["raw"], alpha=result["alpha"]))
    for path in (root / f"{group}.json", root / "panels" / group / f"{binding}.json"):
        saved = _read(path)
        _require(digest(saved) == expected and list(saved["rows"]) == list(saved["off"]) == list(cases),
                 f"Held-out {group} measurement differs from its saved evidence")
    on = {}
    fields = dict(original="effect", off_broken="broken", baseline_structure="structure")
    for name, row in measured["rows"].items():
        baseline = cases[name]["baseline"]
        _require("on" in row and row.get("headroom") == baseline.get("headroom")
                 and all(row.get(key) == baseline[field] for key, field in fields.items()),
                 f"Held-out {group} measurement differs from the OFF baseline")
        if "headroom" in baseline and row.get("case") is not None:
            _require(edits.valid(row.get("direction")) and (
                row["case"] <= 0 or edits.improves(row["original"], row.get("boss"), row["direction"])),
                "Held-out measurement conflicts with the requested direction")
        on[name] = row["on"]
    return on


def _check_selection(root, result, spec, *, drawing=None):
    """When strength was reserved, match the recorded search samples and gain."""
    folder = root / "selection"
    if folder.exists():
        identity = dict(raw=result["raw"]["sha256"], sampler=asdict(TURBO),
                        unit=result.get("strength_unit", 1.), scenes={key: spec[key] for key in PANELS})
        if result.get("policy") is not None:
            identity.update(policy=result["policy"], **(drawing or {}))
        saved = _read(folder / f"{digest(identity)}.json")
        selection = saved["selection"]
        _require(saved["identity"] == identity and saved["selection_sha256"] == digest(selection)
                 and selection["alpha"] == result["alpha"]
                 and all(selection[side] == result["samples"][side] for side in ("off", "on")),
                 "Published strength or samples differ from the saved selection")


def _panels(source, result, spec, model, questions, provider, kept, *, allow_partial=False):
    """Resolve the exact reservation for the published RAW and strength."""
    root = source / "verification" / str(result["updates"])
    panels, pinned = {}, {}
    _require(result.get("strength_mode") == "searched" and type(result["alpha"]) in (float, int)
             and 0 < result["alpha"] < math.inf, "Expected a measured native strength")
    policy = result.get("policy")
    if policy is not None:
        _require(_read(source / "alpha-search-policy.json") == policy, "Published strength policy changed")
    drawing = ({"drawing": _read(source / "drawing-reader-identity.json")}
               if policy is not None and policy.get("hillclimb") else {})
    _check_selection(root, result, spec, drawing=drawing)
    occupied = {row["id"] for row in spec["teaching"]} | set(kept)
    for row in spec["watched"]:
        _require(row["id"] not in occupied, "Panels must be disjoint")
        occupied.add(row["id"])
    seen = {row[side + "_image"]["sha256"] for row in kept.values() for side in ("neutral", "positive")}
    for group in PANELS:
        scenes = spec[group]
        if group == "search":
            cases = _read(source / "search-scenes.json")
            off, on = result["samples"]["off"], result["samples"]["on"]
        else:
            # A judge outage before the panel was rendered leaves only an
            # error status. Never accept such a group as evidence for a pass.
            if allow_partial and (group not in result or (
                    result[group].get("status") == "unmeasured"
                    and set(result[group]) <= {"status", "error_type"})):
                continue
            _require(group in result and {"off", "rows", "status"} <= result[group].keys(),
                     f"Expected retained {group} measurements")
            identity = dict(protocol="matched-panel-v1", group=group, scenes=scenes,
                            raw=result["raw"]["sha256"], runtime=model, alpha=result["alpha"],
                            questions=questions, provider=provider, **drawing)
            if group == "confirmation" and policy is not None and "minimum_effect" in policy:
                identity.update(policy=policy, search_panel_size=len(spec["search"]))
            binding = digest(identity)
            reservation = _read(root / "cases" / group / f"{binding}.json")
            cases = reservation["cases"]
            _require(reservation == dict(binding=binding, cases=cases, cases_sha256=digest(cases)),
                     "Held-out OFF reservation differs from its receipt")
            off = result[group]["off"]
            on = _measurement(root, group, result, binding, cases)
        _require(cases and list(cases) == [scene["id"] for scene in scenes]
                 and set(on) == set(cases)
                 and off == {key: case["off"] for key, case in cases.items()},
                 "Held-out scenes differ from the published evaluation")
        pinned[group] = digest(cases)
        for scene in scenes:
            name = scene["id"]
            case = cases[name]
            pin = case["off"]
            _require(name not in occupied and pin["sha256"] not in seen, "Panels must be disjoint")
            occupied.add(name)
            seen.add(pin["sha256"])
            baseline = case["baseline"]
            expected = {"structure", "effect", "broken"}
            if edits.enabled(spec):
                expected.add("headroom")
                suitable = edits.control(baseline.get("effect"), baseline.get("headroom"), .35)
            else:
                suitable = 0 <= baseline["effect"] <= .35
            _require(set(case) == {"prompt", "seed", "framing", "off", "baseline"}
                     and case["framing"] == scene["framing"] and type(case["seed"]) is int
                     and set(baseline) == expected and baseline["structure"] == "pass" and suitable
                     and 0 <= baseline["broken"] <= .5, "Invalid OFF baseline")
            _image(pin, case["prompt"], case["seed"], model)
            _image(on[name], case["prompt"], case["seed"], model, result=result)
            panels[name] = case
    return panels, pinned


def _targets(directory, model, spec, teachers):
    index = _read(directory / "index.json")
    identity, shards = index["identity"], index["shards"]
    _require(identity["model"] == model, REGENERATE)
    kept = teachers["kept"]
    _require(kept and teachers["selection"]["teaching"] == digest(spec["teaching"])
             and teachers["selection"]["limit"] == len(kept)
             and [shard["row"] for shard in shards] == list(kept),
             "Teacher selection or row order differs from the target cache")
    renders = []
    for shard in shards:
        name = shard["row"]
        pair = kept[name]
        seed = pair["seed"]
        _require(type(seed) is int and Path(name).name == name
                 and shard["path"] == f"{name}-{seed}.pt" and shard["seed"] == seed
                 and shard["count"] == 2 * TURBO.steps and not (directory / shard["path"]).is_symlink(),
                 "Invalid target shard name, seed or row count")
        for side in ("neutral", "positive"):
            renders.append(_image(pair[f"{side}_image"], pair[side], seed, model, teacher=True))
    fingerprint = digest(identity)
    _require(index["input_fingerprint"] == fingerprint
             and index["fingerprint"] == digest(dict(input=fingerprint, shards=shards)),
             "Target manifest fingerprint differs")
    # Reuse the native existing-cache admission. This reconstructs the exact
    # scene and teacher identity and verifies each shard through TargetCache.
    method = identity["field_recipe"]["method"]
    _require(method in (SCENE_METHOD, BLENDED_SCENE_METHOD), REGENERATE)
    variation = "vibe-" + digest(dict(vibe=spec["vibe"], kept=sorted(kept)))[:16]
    cache = add_boss_scenes(SimpleNamespace(identity=model, sampling=TURBO), None, directory,
                            kept, variation=variation, whole_scene=True, scene_method=method)
    _require(cache.index == index, "Target index changed during admission")
    for i, shard in enumerate(shards):
        start = i * shard["count"]
        row = cache[start]
        pair = kept[shard["row"]]
        selection = {side: dict(output=dict(pair[f"{side}_image"], prompt=pair[side], seed=pair["seed"]))
                     for side in ("neutral", "positive")}
        _require(row["seed"] == pair["seed"] and row["row"]["id"] == shard["row"]
                 and row["row"]["selection"] == selection
                 and all(row["row"][side] == pair[side] for side in ("neutral", "positive")),
                 "Target shard contains a different teacher")
        for j in range(shard["count"]):
            entry = cache[start + j]
            _require(entry["position"] == j % TURBO.steps
                     and entry["trajectory"] == ("neutral", "positive")[j // TURBO.steps],
                     "Target denoising trajectory changed")
    return index, digest(renders)


def _fit(training, source, model, result, budget, index):
    rates, updates, horizon = budget["rates"], budget["updates"], budget["horizon"]
    _require(set(budget) == {"rates", "updates", "horizon"}
             and type(updates) is int and type(horizon) is int and 1 <= updates <= horizon
             and updates == result["step"] == result["updates"] and rates == result["rates"]
             and set(rates) == {"g", "d", "particle"}
             and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in rates.values()),
             "Invalid native rates or update budget")
    arm = training / "rates" / digest(rates)[:20]
    cursor = _read(arm / "cursor.json")
    raw = result["raw"]
    _require("federated" not in cursor and not (arm / "pending-update.json").exists(),
             "Expected a completed native fit without a pending update")
    _require(cursor == _read(arm / "updates" / f"{updates:06d}.json") and cursor["step"] == updates
             and cursor["raw"] == result.get("training_raw", raw)
             and all(math.isclose(cursor["rates"][key], v, rel_tol=1e-12) for key, v in rates.items()),
             "Published RAW or rates differ from the committed update")
    path = Path(result["slider"])
    _require(path.parent.resolve(strict=True) == (source / "slider").resolve(strict=True)
             and path.suffix == ".safetensors" and not path.is_symlink(), "Unexpected native release")
    marker = source / "export-policy.json"
    if "export_v2" in result:
        from lumen_studio.export_v2 import verify_retained_delivery

        parent = Path(cursor["raw"]["path"])
        _require(parent.resolve(strict=True).is_relative_to((arm / "attempts").resolve())
                 and not parent.is_symlink(), "Expected the retained local optimizer checkpoint")
        verify_retained_delivery(source, path, result, parent=parent)
    else:
        _require("training_raw" not in result and not Path(str(path) + ".export-v2.json").exists()
                 and (not marker.exists() or _read(marker)["policy"] == "raw"),
                 "Missing calibration evidence for the published teacher")
    native = verify_native_raw(path, sha256=raw["sha256"], size_bytes=raw["bytes"], model_identity=model)
    options = native["options"]
    expected = dict(architecture=JOINT2, preset="unified_v22", seed=1, total_steps=horizon,
                    batch_size=2, sigma=JOINT_SIGMA, response_scale=1., ema_decay=None,
                    variation=index["identity"]["variation"],
                    learning_rates=dict(lr=rates["g"], d_lr_mult=rates["d"] / rates["g"],
                                        prior_lr_mult=rates["particle"] / rates["g"]))
    _require(native["completed_steps"] == native["inherited_steps"] == updates
             and _read(path.with_suffix(".scoped.json"))["cache_identity"]["index"] == index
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
    # Studio freezes prompt slots separately. Carry the original reservation
    # through comparison arms just like the scene and question identities.
    spec = json.loads(documents["spec.json"])
    if (spec.get("prompt_writer") or {}).get("edit_policy") == edits.POLICY:
        path = source / "studio-edit-plan.json"
        _require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 8192,
                 "Missing Studio edit plan")
        data = path.read_bytes()
        expected = dict(host="anima", version=2, phrase_sha256=hashlib.sha256(spec["vibe"].encode()).hexdigest(),
                        ids={k: [row["id"] for row in spec[k]] for k in ("ranking", "confirmation")})
        _require(json.loads(data, object_pairs_hook=_public_fields) == expected, "Studio edit plan differs")
        documents[path.name] = data
    for name in ("training-formulation.json", choice):
        documents[name] = (training / name).read_bytes()
    inputs = {name: json.loads(raw, object_pairs_hook=_public_fields) for name, raw in documents.items()}
    _require(set(model) == {"model", "identity_schema", "sha256", "runtime_sha256", "environment_sha256"}
             and model["model"] == TURBO_MODEL and model["identity_schema"] == "portable-model-v1"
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
             and result["teachers"] == len(teachers["kept"])
             and teachers["selection"].get("edit_policy") == (edits.POLICY if edits.enabled(spec) else None)
             and questions == edits.questions(spec, scene_questions.build(vibe)),
             "Phrase, teacher count or scoring questions changed")
    targets = training / "targets"
    index, teacher_renders = _targets(targets, model, spec, teachers)
    fit = _fit(training, source, model, result, inputs[choice], index)
    panels, pinned = _panels(source, result, spec, model, questions, provider, teachers["kept"])
    files = {name: hashlib.sha256(data).hexdigest() for name, data in documents.items()}
    files["targets/index.json"] = file_hash(targets / "index.json")
    manifest = dict(schema=SCHEMA, source=str(source), model=model, provider=provider, vibe=vibe,
                    formulation=DEFAULT_FORMULATION, fingerprint=index["fingerprint"],
                    manifest_sha256=index["identity"]["manifest_sha256"], panels_sha256=digest(panels),
                    files=files, teacher_renders_sha256=teacher_renders, panel_sha256=pinned,
                    result=digest(result), **fit)
    return dict(manifest, digest=digest(manifest)), panels, documents, targets.resolve()


def inspect_source(source: Path, model_identity: dict) -> dict:
    """Validate a trusted native study without creating an experiment.

    The returned manifest is private. A later prepare always recaptures the
    study, so this inspection cannot substitute for the experiment's pins.
    """
    return _capture(source, model_identity)[0]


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
    manifest = snapshot[0]
    _require(checksum == manifest["digest"]
             and digest(_read(directory / "comparison-panels.json")) == manifest["panels_sha256"],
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
    if "studio-edit-plan.json" in manifest["files"]:
        _require(file_hash(root / "studio-edit-plan.json") == manifest["files"]["studio-edit-plan.json"],
                 "Comparison arm edit plan changed")
    partial = result.get("qualification", {}).get("status") != "passed"
    panels, pinned = _panels(root, result, _read(root / "spec.json"), manifest["model"],
                             _read(root / "scene-questions.json"), manifest["provider"],
                             _read(root / "teachers.json")["kept"], allow_partial=partial)
    _require(all(value == manifest["panel_sha256"][key] for key, value in pinned.items())
             and (partial or digest(panels) == manifest["panels_sha256"]),
             "Held-out cases differ from the frozen study")
    return panels


def bind(directory: Path, root: Path, model_identity: dict) -> dict:
    """Bind a fresh ordinary study, returning the OFF cases for regime.run(panels=...)."""
    _, panels, documents, targets = _verified(directory, model_identity)
    reserved = set(documents) | {"rates", "targets", "matched-scene-v2", "images", "readings", "verification",
                                 "provider-readings", "fit-time.json", "training-formulation.lock", "search",
                                 "slider", "slider-generations", "result.json", "pending-slider.json",
                                 "search-scenes.json", "data-config.json", "comparison.json", "studio-edit-plan.json"}
    _require(not root.is_symlink() and root.is_dir()
             and all(p.name not in reserved and not p.name.startswith("regime-rates-") for p in root.iterdir()),
             "A fresh comparison arm without training state is required")
    for name, data in documents.items():
        fd = os.open(root / name, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
    (root / "targets").symlink_to(targets, target_is_directory=True)
    return panels

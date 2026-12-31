"""Offline, tiny Turbo study records. No model, provider or training calls."""
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from lumen_studio.contracts import atomic_json, digest, file_hash
from lumen_studio.joint_critic import JOINT2, JOINT_SIGMA
from lumen_studio.model_profiles import TURBO, TURBO_MODEL
from lumen_studio.paired_profile import DEFAULT_FORMULATION
from lumen_studio.study import directional_edits as edits, scene_questions
from lumen_studio.study.boss_targets import add_boss_scenes
from lumen_studio.study.judge import provider_identity
from lumen_studio_scoped import PROFILE, policy
from lumen_studio_scoped.training import RAW_SCHEMA, file_pin, source_identity

inputs = import_module("research.vibe-regime.federated_inputs")


def read(path):
    return json.loads(path.read_bytes())


def _image(root, model, prompt, seed, *, result=None):
    identity = dict(prompt=prompt, seed=seed, runtime=model, size=512, sampler=TURBO.label,
                    raw=None, variation=None, gains=None)
    if result:
        identity.update(raw=result["raw"]["sha256"], variation=f"regime-{result['updates']}",
                        gains=[result["alpha"]] * TURBO.steps)
    path = root / "images" / digest(identity) / "image.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color="#" + digest(identity)[:6]).save(path)
    record = asdict(file_pin(path))
    atomic_json(path.with_name("render.json"), dict(identity=identity, image=record))
    return record


def measured_panels(root, result, panels, *, score=.8):
    """Add synthetic searched samples, reservations and matched-panel receipts to a test arm."""
    model = read(root / "training-model.json")
    spec = read(root / "spec.json")
    folder = root / "verification" / str(result["updates"])
    for group in inputs.PANELS:
        cases = {scene["id"]: panels[scene["id"]] for scene in spec[group]}
        off = {key: case["off"] for key, case in cases.items()}
        on = {key: _image(root, model, case["prompt"], case["seed"], result=result)
              for key, case in cases.items()}
        if group == "search":
            atomic_json(root / "search-scenes.json", cases)
            result["samples"] = dict(off=off, on=on)
            continue
        binding = digest(dict(protocol="matched-panel-v1", group=group, scenes=spec[group],
                              raw=result["raw"]["sha256"], runtime=model, alpha=result["alpha"],
                              questions=read(root / "scene-questions.json"),
                              provider=read(root / "decision-provider.json")))
        atomic_json(folder / "cases" / group / f"{binding}.json",
                    dict(binding=binding, cases=cases, cases_sha256=digest(cases)))
        rows = {}
        for key, case in cases.items():
            baseline = case["baseline"]
            rows[key] = dict(case=score, on=on[key], original=baseline["effect"], off_broken=baseline["broken"],
                             baseline_structure=baseline["structure"], candidate_structure="pass")
            if "headroom" in baseline:
                rows[key].update(headroom=baseline["headroom"], boss=1., direction=1.)
        measured = dict(off=off, status="pass", score=score, working=len(cases), rows=rows)
        result[group] = measured
        receipt = dict(**measured, binding=binding, alpha=result["alpha"], raw=result["raw"],
                       measurement_sha256=digest(measured))
        atomic_json(folder / "panels" / group / f"{binding}.json", receipt)
        atomic_json(folder / f"{group}.json", receipt)
    identity = dict(raw=result["raw"]["sha256"], sampler=asdict(TURBO), unit=1.,
                    scenes={k: spec[k] for k in inputs.PANELS})
    selection = dict(alpha=result["alpha"], groups=["confirmation", "ranking"], **result["samples"])
    atomic_json(folder / "selection" / f"{digest(identity)}.json",
                dict(identity=identity, selection=selection, selection_sha256=digest(selection)))


def completed_study(source: Path, *, nested=False, runtime=None, directional=False):
    """Create a miniature completed study with an actual serialized target cache."""
    source.mkdir(mode=0o700)
    training = source / "matched-scene-v2" if nested else source
    model = runtime.identity if runtime else dict(
        model=TURBO_MODEL, identity_schema="portable-model-v1", sha256="a" * 64,
        environment_sha256="b" * 64, runtime_sha256="c" * 64)
    vibe = "evening light"
    groups = ("teaching", "watched", "search", "confirmation", "ranking")
    spec = dict(vibe=vibe)
    for i, group in enumerate(groups, 1):
        spec[group] = [dict(id=group, neutral=f"scene {i}", seed=i, framing="full")]
    spec["teaching"][0]["treatments"] = [dict(positive="evening!")]
    provider, questions = provider_identity(None), scene_questions.build(vibe)
    if directional:
        spec["prompt_writer"] = dict(edit_policy=edits.POLICY)
        questions = edits.questions(spec, questions)
        atomic_json(source / "studio-edit-plan.json", dict(version=2, host="anima",
                    phrase_sha256=hashlib.sha256(vibe.encode()).hexdigest(),
                    ids={k: [k] for k in ("ranking", "confirmation")}))
    atomic_json(source / "spec.json", spec)
    atomic_json(source / "decision-provider.json", provider)
    atomic_json(source / "scene-questions.json", questions)
    atomic_json(source / "training-model.json", model)
    atomic_json(source / "studio-request.json", {"api_key": "do-not-copy"})
    atomic_json(training / "training-formulation.json", dict(schema=1, formulation=DEFAULT_FORMULATION))

    def teacher_image(prompt):
        ref = _image(source, model, prompt, 1)
        return dict(path=ref["path"], sha256=ref["sha256"])

    kept = dict(teaching=dict(seed=1, neutral="scene 1", positive="evening!", framing="full",
                              neutral_image=teacher_image("scene 1"), positive_image=teacher_image("evening!")))
    atomic_json(source / "teachers.json", dict(vibe=vibe, kept=kept,
                selection=dict(teaching=digest(spec["teaching"]), limit=1, protocol="matched-scene-v2",
                               **({"edit_policy": edits.POLICY} if directional else {}))))
    variation = "vibe-" + digest(dict(vibe=vibe, kept=sorted(kept)))[:16]
    # Exercise the production target writer with deterministic 1x4x1x2x2 fields.
    synthetic = SimpleNamespace(
        identity=model, device=torch.device("cpu"), mixer=SimpleNamespace(scales=lambda _: nullcontext()),
        noise=lambda seed, *args: torch.randn(1, 4, 1, 2, 2, generator=torch.Generator().manual_seed(seed)),
        encode=lambda prompt: torch.full((1, 2, 8), .2 if prompt == "scene 1" else .3),
        scheduler=lambda n: SimpleNamespace(timesteps=range(1000, 0, -100)),
        predict=lambda latent, time, embedding: torch.full_like(latent, embedding.mean().item() - .2),
        step=lambda scheduler, field, time, latent: latent - field)
    cache = add_boss_scenes(synthetic, None, training / "targets", kept,
                            variation=variation, whole_scene=True)
    rates = dict(g=.00075, d=.009, particle=.03)
    atomic_json(training / "regime-rates-1.json", dict(rates=rates, updates=1, horizon=4))

    # The comparison reads the completed release's pins, never the old optimizer.
    path = source / "slider/slider.safetensors"
    path.parent.mkdir()
    path.write_bytes(b"fixture release")
    raw = asdict(file_pin(path))
    sources = source_identity(JOINT2)
    options = dict(architecture=JOINT2, preset="unified_v22", seed=1, total_steps=4, batch_size=2,
                   sigma=JOINT_SIGMA, response_scale=1., variation=variation, ema_decay=None,
                   learning_rates=dict(lr=rates["g"], d_lr_mult=rates["d"] / rates["g"],
                                       prior_lr_mult=rates["particle"] / rates["g"]))
    init = dict(schema=policy.SCHEMA, policy=policy.POLICIES["anima"], cohort_id="fixture",
                seed=1, completed_steps=0, selection="raw", source_identity=sources)
    atomic_json(path.with_suffix(".scoped.json"), dict(
        schema=RAW_SCHEMA, profile=PROFILE, native_RAW_sha256=raw["sha256"], selection="raw",
        model_identity=model, options=options, cache_identity=dict(index=cache.index),
        sources=sources, cohort_id="fixture", completed_steps=1, initialization=init))
    atomic_json(path.with_suffix(".engine.json"), dict(schema="anima-engine-export-v1",
                sha256=raw["sha256"], weights="live", completed_steps=1))
    result = dict(vibe=vibe, raw=raw, slider=str(path), updates=1, step=1, rates=rates,
                  alpha=1., strength_mode="searched", teachers=1, qualification=dict(status="passed"))
    arm = training / "rates" / digest(rates)[:20]
    for name in ("cursor.json", "updates/000001.json"):
        atomic_json(arm / name, dict(step=1, rates=rates, raw=raw))
    panels = {}
    for group in groups[2:]:
        scene, = spec[group]
        off = _image(source, model, scene["neutral"], scene["seed"])
        panels[scene["id"]] = dict(prompt=scene["neutral"], seed=scene["seed"], framing="full",
                                    off=off, baseline=dict(effect=.1, broken=0., structure="pass"))
        if directional:
            panels[scene["id"]]["baseline"].update(effect=.5, headroom=1.)
    measured_panels(source, result, panels)
    atomic_json(source / "result.json", result)
    return model


def test_directional_comparison_keeps_the_reserved_groups_and_measurements(tmp_path):
    source, directory, arm = tmp_path / "done", tmp_path / "inputs", tmp_path / "arm"
    model = completed_study(source, directional=True)
    manifest = inputs.prepare(source, directory, model)
    arm.mkdir()
    panels = inputs.bind(directory, arm, model)
    plan = "studio-edit-plan.json"
    assert (source / plan).read_bytes() == (arm / plan).read_bytes()
    assert all(case["baseline"]["headroom"] == 1. for case in panels.values())
    result = read(source / "result.json")
    assert inputs.verified_panels(source, result, manifest) == panels
    saved = read(source / plan)
    atomic_json(source / plan, dict(saved, version=1))
    with pytest.raises(ValueError, match="edit plan"):
        inputs.verify(directory, model)
    with pytest.raises(ValueError, match="edit plan"):
        inputs.verified_panels(source, result, manifest)


@pytest.mark.parametrize("nested", [False, True])
def test_three_fresh_arms_share_only_the_frozen_inputs(tmp_path, nested):
    source, directory = tmp_path / "done", tmp_path / "inputs"
    model = completed_study(source, nested=nested)
    training = source / "matched-scene-v2" if nested else source
    before = {p: file_hash(p) for p in tmp_path.rglob("*") if p.is_file()}
    inspected = inputs.inspect_source(source, model)
    assert before == {p: file_hash(p) for p in tmp_path.rglob("*") if p.is_file()}
    manifest = inputs.prepare(source, directory, model)
    assert manifest == inspected
    assert manifest == inputs.verify(directory, model) == read(directory / "manifest.json")
    assert manifest["fingerprint"] == read(training / "targets/index.json")["fingerprint"]
    assert directory.stat().st_mode & 0o777 == 0o700
    assert (manifest["updates"], manifest["horizon"], manifest["seed"]) == (1, 4, 1)
    assert manifest["rates"] == read(training / "regime-rates-1.json")["rates"]
    assert "do-not-copy" not in json.dumps(manifest)
    held_out = inputs.verified_panels(source, read(source / "result.json"), manifest)
    for name in ("native", "master", "one-worker"):
        root = tmp_path / name
        root.mkdir()
        atomic_json(root / "supervisor.json", {"arm": name})
        panels = inputs.bind(directory, root, model)
        assert panels == held_out and set(panels) == set(inputs.PANELS)
        assert digest(panels) == manifest["panels_sha256"]
        assert (root / "targets").samefile(training / "targets")
        assert all(file_hash(root / path) == sha for path, sha in manifest["files"].items())
        assert not any((root / p).exists() for p in ("rates", "slider", "result.json", "studio-request.json"))
        with pytest.raises(ValueError, match="fresh comparison arm"):
            inputs.bind(directory, root, model)
    with pytest.raises(FileExistsError):
        inputs.prepare(source, directory, model)


@pytest.mark.parametrize("case", ["shard", "teacher", "off", "raw", "formulation", "budget", "seed",
                                  "manifest", "panel", "provider", "reservation", "questions", "cursor"])
def test_saved_evidence_is_rechecked_on_every_bind(tmp_path, case):
    source, directory, root = tmp_path / "done", tmp_path / "inputs", tmp_path / "arm"
    model = completed_study(source)
    inputs.prepare(source, directory, model)
    root.mkdir()
    damaged = {
        "shard": next((source / "targets").glob("*.pt")),
        "teacher": Path(read(source / "teachers.json")["kept"]["teaching"]["neutral_image"]["path"]),
        "off": Path(read(source / "search-scenes.json")["search"]["off"]["path"]),
        "raw": source / "slider/slider.safetensors",
    }
    if case in damaged:
        damaged[case].write_bytes(b"tampered")
    else:
        path, key, value = {
            "formulation": (source / "training-formulation.json", "formulation", "legacy"),
            "budget": (source / "regime-rates-1.json", "horizon", 5),
            "seed": (source / "slider/slider.scoped.json", "options", {"seed": 7}),
            "manifest": (directory / "manifest.json", "updates", 2),
            "panel": (directory / "comparison-panels.json", "ranking", {}),
            "provider": (source / "decision-provider.json", "api_key", "not-for-training"),
            "reservation": (next((source / "verification/1/cases").glob("ranking/*.json")), "cases", {}),
            "questions": (source / "scene-questions.json", "pair", {}),
            "cursor": (next((source / "rates").glob("*/cursor.json")), "step", 0),
        }[case]
        atomic_json(path, {**read(path), key: value})
    with pytest.raises(ValueError):
        inputs.verify(directory, model)
    with pytest.raises(ValueError):
        inputs.bind(directory, root, model)
    assert not list(root.iterdir())


def test_old_cache_requires_regeneration_not_relabelling(tmp_path):
    source, directory = tmp_path / "done", tmp_path / "inputs"
    model = completed_study(source)
    with pytest.raises(ValueError, match="Regenerate targets"):
        inputs.prepare(source, directory, dict(model, environment_sha256="d" * 64))
    index = source / "targets/index.json"
    recorded = read(index)
    recorded["identity"]["model"]["environment_sha256"] = "d" * 64
    atomic_json(index, recorded)
    with pytest.raises(ValueError, match="Regenerate targets"):
        inputs.prepare(source, directory, model)
    assert not directory.exists() and read(index) == recorded


def test_reject_escaping_shards_and_overlapping_panels(tmp_path):
    source, directory = tmp_path / "done", tmp_path / "inputs"
    model = completed_study(source)
    shard = next((source / "targets").glob("*.pt"))
    moved = shard.rename(tmp_path / "elsewhere.pt")
    shard.symlink_to(moved)
    with pytest.raises(ValueError, match="target shard"):
        inputs.prepare(source, directory, model)
    shard.unlink()
    moved.rename(shard)
    path = source / "spec.json"
    spec = read(path)
    spec["watched"][0]["id"] = "search"
    atomic_json(path, spec)
    with pytest.raises(ValueError, match="disjoint"):
        inputs.prepare(source, directory, model)
    assert not directory.exists()


def test_current_refit_can_use_compatible_old_teacher_images_only(tmp_path):
    from lumen_studio.provenance import before_hypergan

    replay = read(Path(__file__).parents[1] / "configs/anima/hypergan-replay.json")
    model = dict(model=TURBO_MODEL, identity_schema="portable-model-v1", sha256="a" * 64,
                 environment_sha256=replay["current_environment"],
                 runtime_sha256=replay["models"][TURBO_MODEL]["current_runtime"])
    source, directory = tmp_path / "done", tmp_path / "inputs"
    completed_study(source, runtime=SimpleNamespace(identity=model))
    archived = before_hypergan(model)

    def change_image_runtime(ref):
        path = Path(ref["path"]).with_name("render.json")
        saved = read(path)
        saved["identity"]["runtime"] = archived
        atomic_json(path, saved)

    change_image_runtime(read(source / "teachers.json")["kept"]["teaching"]["positive_image"])
    assert inputs.prepare(source, directory, model) == inputs.verify(directory, model)
    change_image_runtime(read(source / "search-scenes.json")["search"]["off"])
    with pytest.raises(ValueError, match="runtime"):
        inputs.verify(directory, model)


def test_private_settings_cannot_leak_into_bound_arm(tmp_path):
    source, directory = tmp_path / "done", tmp_path / "inputs"
    model = completed_study(source)
    path = source / "spec.json"
    atomic_json(path, dict(read(path), prompt_writer={"api_key": "not-for-training"}))
    with pytest.raises(ValueError, match="private settings"):
        inputs.prepare(source, directory, model)
    assert not directory.exists()


@pytest.mark.parametrize("damage", [
    "latest", "bound", "missing", "selection", "search_on", "on", "prompt", "seed", "runtime",
    "raw", "variation", "gains", "original", "off_broken", "baseline_structure", "missing_reading",
])
def test_both_capture_and_arm_validation_reject_changed_evidence(tmp_path, damage):
    source = tmp_path / "done"
    model = completed_study(source)
    manifest = inputs.prepare(source, tmp_path / "frozen", model)
    result = read(source / "result.json")
    folder = source / "verification/1"
    latest = folder / "ranking.json"
    receipt = read(latest)
    bound = folder / "panels/ranking" / f"{receipt['binding']}.json"
    row = result["ranking"]["rows"]["ranking"]
    if damage in ("latest", "bound"):
        atomic_json(latest if damage == "latest" else bound, dict(receipt, measurement_sha256="0" * 64))
    elif damage == "missing":
        bound.unlink()
    elif damage == "selection":
        path = next((folder / "selection").glob("*.json"))
        doc = read(path)
        doc["selection"]["alpha"] = 1.5
        atomic_json(path, dict(doc, selection_sha256=digest(doc["selection"])))
    elif damage in ("search_on", "on"):
        ref = row["on"] if damage == "on" else result["samples"]["on"]["search"]
        Path(ref["path"]).write_bytes(b"altered")
    elif damage in ("original", "off_broken", "baseline_structure", "missing_reading"):
        # A consistent rewrite of all measurements still contradicts the frozen OFF case.
        if damage == "missing_reading":
            del row["original"]
        else:
            row[damage] = "fail" if damage == "baseline_structure" else .25
        receipt.update(result["ranking"], measurement_sha256=digest(result["ranking"]))
        atomic_json(bound, receipt)
        atomic_json(latest, receipt)
        atomic_json(source / "result.json", result)
    else:
        path = Path(row["on"]["path"]).with_name("render.json")
        doc = read(path)
        doc["identity"][damage] = {"prompt": "other", "seed": 77, "runtime": dict(model, sha256="d" * 64),
                                   "raw": "c" * 64, "variation": "regime-2", "gains": [2.] * 10}[damage]
        atomic_json(path, doc)
    with pytest.raises(ValueError):
        inputs.verified_panels(source, result, manifest)
    with pytest.raises(ValueError):
        inputs.prepare(source, tmp_path / "new", model)


def test_row_order_is_bound_even_when_dictionary_hashes_match(tmp_path):
    source = tmp_path / "done"
    model = completed_study(source)
    inputs.prepare(source, tmp_path / "first", model)
    cases = read(tmp_path / "first/comparison-panels.json")
    result = read(source / "result.json")
    spec = read(source / "spec.json")
    second = dict(id="ranking2", neutral="extra", seed=11, framing="full")
    spec["ranking"].append(second)
    atomic_json(source / "spec.json", spec)
    cases["ranking2"] = dict(cases["ranking"], prompt="extra", seed=11, off=_image(source, model, "extra", 11))
    measured_panels(source, result, cases)
    atomic_json(source / "result.json", result)
    manifest = inputs.prepare(source, tmp_path / "second", model)
    folder = source / "verification/1"
    receipt = read(folder / "ranking.json")
    receipt["rows"] = dict(reversed(list(receipt["rows"].items())))
    atomic_json(folder / "panels/ranking" / f"{receipt['binding']}.json", receipt)
    with pytest.raises(ValueError, match="ranking"):
        inputs.verified_panels(source, result, manifest)


def test_partial_arm_checks_retained_rows_and_cannot_claim_pass(tmp_path):
    source = tmp_path / "done"
    model = completed_study(source)
    manifest = inputs.prepare(source, tmp_path / "inputs", model)
    result = read(source / "result.json")
    result["confirmation"] = dict(status="unmeasured", error_type="RuntimeError")
    with pytest.raises(ValueError, match="confirmation"):
        inputs.verified_panels(source, result, manifest)
    result["qualification"] = dict(status="unmeasured")
    assert set(inputs.verified_panels(source, result, manifest)) == {"search", "ranking"}
    Path(result["ranking"]["rows"]["ranking"]["on"]["path"]).unlink()
    with pytest.raises(ValueError, match="image"):
        inputs.verified_panels(source, result, manifest)


def test_inspection_rejects_federated_cursor_even_with_zero_workers(tmp_path):
    source = tmp_path / "done"
    model = completed_study(source, nested=False)
    cursor, = source.glob("rates/*/cursor.json")
    atomic_json(cursor, dict(read(cursor), federated={"events": []}))
    with pytest.raises(ValueError, match="completed native fit"):
        inputs.inspect_source(source, model)


def test_refuse_prior_search_work_or_an_incomplete_source(tmp_path):
    source, directory, root = tmp_path / "done", tmp_path / "inputs", tmp_path / "arm"
    model = completed_study(source)
    inputs.prepare(source, directory, model)
    (root / "search").mkdir(parents=True)
    with pytest.raises(ValueError, match="fresh comparison"):
        inputs.bind(directory, root, model)
    arm = next((source / "rates").iterdir())
    atomic_json(arm / "pending-update.json", {})
    with pytest.raises(ValueError, match="pending update"):
        inputs.verify(directory, model)
    (arm / "pending-update.json").unlink()
    cursor = dict(read(arm / "cursor.json"), federated={"events": []})
    atomic_json(arm / "cursor.json", cursor)
    atomic_json(arm / "updates/000001.json", cursor)
    with pytest.raises(ValueError, match="completed native"):
        inputs.prepare(source, tmp_path / "new", model)

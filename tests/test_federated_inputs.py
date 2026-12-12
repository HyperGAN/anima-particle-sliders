"""Offline, tiny Turbo study records. No model, provider or training calls."""
from contextlib import nullcontext
from dataclasses import asdict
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
from lumen_studio.study import scene_questions
from lumen_studio.study.boss_targets import add_boss_scenes
from lumen_studio.study.judge import provider_identity
from lumen_studio_scoped import PROFILE, policy
from lumen_studio_scoped.training import RAW_SCHEMA, file_pin, source_identity

inputs = import_module("research.vibe-regime.federated_inputs")


def read(path):
    return json.loads(path.read_bytes())


def completed_study(source: Path, *, nested=False, runtime=None):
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
    atomic_json(source / "spec.json", spec)
    atomic_json(source / "decision-provider.json", provider)
    atomic_json(source / "scene-questions.json", questions)
    atomic_json(source / "training-model.json", model)
    atomic_json(source / "studio-request.json", {"api_key": "do-not-copy"})
    atomic_json(training / "training-formulation.json", dict(schema=1, formulation=DEFAULT_FORMULATION))

    def image(prompt, seed):
        identity = dict(prompt=prompt, seed=seed, runtime=model, size=512, sampler=TURBO.label,
                        raw=None, variation=None, gains=None)
        path = source / "images" / digest(identity) / "image.png"
        path.parent.mkdir(parents=True)
        Image.new("RGB", (8, 8), color=(seed, len(prompt), 1)).save(path)
        record = asdict(file_pin(path))
        atomic_json(path.with_name("render.json"), dict(identity=identity, image=record))
        return record

    def teacher_image(prompt):
        ref = image(prompt, 1)
        return dict(path=ref["path"], sha256=ref["sha256"])

    kept = dict(teaching=dict(seed=1, neutral="scene 1", positive="evening!", framing="full",
                              neutral_image=teacher_image("scene 1"), positive_image=teacher_image("evening!")))
    atomic_json(source / "teachers.json", dict(vibe=vibe, kept=kept,
                selection=dict(teaching=digest(spec["teaching"]), limit=1, protocol="matched-scene-v2")))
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
    options = dict(architecture=JOINT2, preset="unified_v17", seed=1, total_steps=4, batch_size=2,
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
    for group in groups[2:]:
        scene, = spec[group]
        off = image(scene["neutral"], scene["seed"])
        cases = {scene["id"]: dict(prompt=scene["neutral"], seed=scene["seed"], framing="full",
                                   off=off, baseline=dict(effect=.1, broken=0., structure="pass"))}
        if group == "search":
            atomic_json(source / "search-scenes.json", cases)
            result["samples"] = dict(off={group: off})
            continue
        binding = digest(dict(protocol="matched-panel-v1", group=group, scenes=spec[group],
                              raw=raw["sha256"], runtime=model, alpha=1., questions=questions, provider=provider))
        root = source / "verification/1"
        atomic_json(root / "cases" / group / f"{binding}.json",
                    dict(binding=binding, cases=cases, cases_sha256=digest(cases)))
        measured = dict(off={group: off}, status="pass", score=.8, working=1)
        result[group] = measured
        atomic_json(root / f"{group}.json", dict(**measured, binding=binding, alpha=1., raw=raw,
                                                 measurement_sha256=digest(measured)))
    atomic_json(source / "result.json", result)
    return model


@pytest.mark.parametrize("nested", [False, True])
def test_three_fresh_arms_share_only_the_frozen_inputs(tmp_path, nested):
    source, directory = tmp_path / "done", tmp_path / "inputs"
    model = completed_study(source, nested=nested)
    training = source / "matched-scene-v2" if nested else source
    manifest = inputs.prepare(source, directory, model)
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

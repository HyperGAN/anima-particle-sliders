"""Synthetic CPU checks of the packaged trainer's opt-in teacher review."""

from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from lumen_studio.cache import TargetCache
from lumen_studio.contracts import atomic_json, digest, file_hash
from lumen_studio.model_profiles import TURBO
from lumen_studio.study import cli
from lumen_studio.study.outputs import read
from lumen_studio.vibe import validate_manifest


@pytest.fixture
def study(tmp_path, monkeypatch):
    pytest.importorskip("particle_sliders_vibe.teacher_review")
    renders, checks, reviews = [], [], []
    answers = {"a-new": 1., "a-best": .25, "c-new": .75, "c-best": .1}
    scores = {"a-best": .97, "a-new": .78, "a-faint": .74, "a-unmatched": .99, "a-broken": .98,
              "b-only": .75, "c-best": .96, "c-new": .88, "d": .36}

    def render(prompt, seed, **kwargs):
        renders.append((prompt, seed))
        return Image.new("RGB", (8, 8), (len(renders), 0, 0))

    def prompt(raw):
        with Image.open(BytesIO(raw)) as image:
            return renders[image.getpixel((0, 0))[0] - 1][0]

    def decide(self, images, state, questions):
        names = [prompt(image.raw) for image in images]
        if list(questions) == ["effect"]:
            return {"effect": scores.get(names[0], .1)}
        before, after = names
        assert before == after.split("-")[0]
        if list(questions) == ["paired_effect"]:
            checks.append(after)
            return {"paired_effect": .1 if after == "a-unmatched" else .95}
        assert list(questions) == ["useful"] and "sunlight" in state
        reviews.append(after)
        return None if answers[after] is None else {"useful": answers[after]}

    runtime = SimpleNamespace(
        identity={"model": "fixture"}, device="cpu", sampling=TURBO, close=lambda: None, render=render,
        mixer=SimpleNamespace(scales=lambda _: nullcontext()), noise=lambda *_: torch.zeros((2, 2)),
        scheduler=lambda n: SimpleNamespace(timesteps=range(n)),
        encode=lambda text: torch.tensor(scores.get(text, .1)),
        predict=lambda latent, t, embedding: torch.full_like(latent, embedding.item()),
        step=lambda scheduler, velocity, timestep, latent: latent + velocity)
    monkeypatch.setattr(torch.cuda, "set_device", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=2**32))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *_: None)
    monkeypatch.setattr("lumen_studio.model_profiles.model_profile", lambda _: TURBO)
    monkeypatch.setattr("lumen_studio.model_profiles.load_runtime", lambda *a, **kw: runtime)
    monkeypatch.setattr("lumen_studio.core_source.verify_joint_core", lambda: "fixture")
    monkeypatch.setattr("lumen_studio.study.judge.StudyJudge._decide", decide)
    monkeypatch.setattr("lumen_studio.vibe_integrity.FrameIntegrity.calibrate", lambda _: {"passed": True})
    monkeypatch.setattr("lumen_studio.vibe_integrity.FrameIntegrity.check", lambda _, ref: {
        "status": "fail" if prompt(Path(ref.path).read_bytes()) == "a-broken" else "pass"})
    config = {"scene_phrase": True, "effect": {}, "neutral_ceiling": .35, "teachers": [
        {"neutral": name, "seed": i, "treatments": [k for k in scores if k.startswith(name + "-")] or ["d-on"]}
        for i, name in enumerate("abcd")]}
    panels = {group: [{"prompt": f"{group}{i}", "seed": i + 100} for i in range(2)]
              for group in ("rates", "steps", "confirm")}
    spec = tmp_path / "spec.json"
    atomic_json(spec, {"concepts": {"sunlight": config}, "validation": panels})
    args = ["--out", str(tmp_path), "--model-dir", ".", "--vibe", "sunlight", "--spec", str(spec),
            "--min-teachers", "1", "--prepare-only"]
    return SimpleNamespace(args=args, renders=renders, checks=checks, reviews=reviews, answers=answers)


def test_review_preserves_round_membership_native_inputs_and_panels(study, tmp_path):
    study.answers["a-new"] = None
    assert cli.main([*study.args, "--review-teachers"]) == 2
    assert not (tmp_path / "manifest.json").exists() and not (tmp_path / "validation.json").exists()
    assert study.checks == ["a-best", "a-new", "a-unmatched", "b-only", "c-best", "c-new"]
    assert ("d-on", 3) not in study.renders
    original = read(tmp_path / "teacher-admissions.json")
    assert [r["positive"] for r in original["rows"]] == ["a-best", "b-only", "c-best"]
    before = list(study.renders)
    study.answers["a-new"] = 1.
    assert cli.main(study.args) == 0
    assert study.reviews == ["c-new", "c-best", "a-best", "a-new", "a-new"]
    assert study.renders == before + [(f"{group}{i}", i + 100) for group in ("rates", "steps", "confirm")
                                      for i in range(2)]
    final = read(tmp_path / "manifest.json")
    validate_manifest(final)
    assert final["collection_identity"]["teacher_review"] == read(tmp_path / "data-config.json")["teacher_review"]
    assert [r["positive"] for r in final["rows"]] == ["a-new", "b-only", "c-new"]
    assert final["rows"][1] == original["rows"][1] and final["sha256"] != original["sha256"]
    cache = TargetCache(tmp_path / "frozen/targets")
    assert len(cache) == 60 and cache.index["identity"]["manifest_sha256"] == final["sha256"]
    for i, score in enumerate((.78, .75, .88)):
        assert cache[i * 20]["row"] == final["rows"][i]
        torch.testing.assert_close(cache[i * 20]["positive"], torch.full((2, 2), score))
    frozen = ["teacher-decisions.json", "teacher-admissions.json", "teacher-review.json", "manifest.json",
              "validation.json", "frozen/targets/index.json"]
    pins = {name: file_hash(tmp_path / name) for name in frozen}
    study.answers.clear()
    assert cli.main(study.args) == 0
    assert cli.main([*study.args, "--no-review-teachers"]) == 2
    assert pins == {name: file_hash(tmp_path / name) for name in frozen}
    assert len(study.renders) == len(before) + 6 and len(study.checks) == 6


def test_no_eligible_alternatives_cost_no_questions(study, tmp_path):
    spec = read(tmp_path / "spec.json")
    for scene in spec["concepts"]["sunlight"]["teachers"]:
        scene["treatments"] = [t for t in scene["treatments"] if not t.endswith("-new")]
    atomic_json(tmp_path / "spec.json", spec)
    assert cli.main([*study.args, "--review-teachers"]) == 0
    assert not study.reviews and not read(tmp_path / "teacher-review.json")["readings"]
    assert read(tmp_path / "teacher-admissions.json")["rows"] == read(tmp_path / "manifest.json")["rows"]


@pytest.mark.parametrize("damage", ["original", "decisions", "missing", "manifest", "judge", "early", "frozen"])
def test_review_tampering_fails_before_new_questions(study, tmp_path, damage, monkeypatch):
    assert cli.main([*study.args, "--review-teachers"]) == 0
    study.answers.clear()
    if damage == "original":
        row = read(tmp_path / "teacher-admissions.json")["rows"][0]
        Path(row["selection"]["positive"]["output"]["path"]).write_bytes(b"changed")
    elif damage == "decisions":
        atomic_json(tmp_path / "teacher-decisions.json", [])
    elif damage == "missing":
        (tmp_path / "teacher-review.json").unlink()
    elif damage == "judge":
        monkeypatch.setattr("lumen_studio.study.teachers.JEV_MODEL", "different")
    elif damage == "early":
        saved = read(tmp_path / "teacher-review.json")
        saved.pop("sha256")
        saved["finished_early"] = True
        saved["sha256"] = digest(saved)
        atomic_json(tmp_path / "teacher-review.json", saved)
    elif damage == "frozen":
        (tmp_path / "manifest.json").unlink()
        (tmp_path / "teacher-review.json").unlink()
    else:
        atomic_json(tmp_path / "manifest.json", read(tmp_path / "teacher-admissions.json"))
    assert cli.main(study.args) == 2
    assert len(study.reviews) == 4


def test_no_retrofit_or_replacement_of_recipe_bound_teachers(tmp_path):
    args = ["--out", str(tmp_path), "--model-dir", ".", "--vibe", "Final Boss", "--review-teachers"]
    with pytest.raises(SystemExit):
        cli.arguments([*args, "--boss-targets", "late-cues"])
    atomic_json(tmp_path / "data-config.json", {"schema": cli.STUDY_SCHEMA})
    atomic_json(tmp_path / "manifest.json", {"old": True})
    assert cli.main(args) == 2
    assert read(tmp_path / "manifest.json") == {"old": True}
    assert not (tmp_path / "status.json").exists()

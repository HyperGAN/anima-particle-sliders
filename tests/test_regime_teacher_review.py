"""Offline integration of matched-scene collection with the optional Vibe reviewer."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from lumen_studio.contracts import atomic_json, file_hash
from lumen_studio.study.outputs import read
from lumen_studio_scoped.training import file_pin

FLAG = "ANIMA_REGIME_REVIEW_TEACHERS"


@pytest.fixture
def regime(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "research/vibe-regime"))
    monkeypatch.delenv(FLAG, raising=False)
    import regime
    return regime


@pytest.fixture
def trial(regime, tmp_path, monkeypatch):
    pytest.importorskip("particle_sliders_vibe.teacher_review")
    monkeypatch.setenv(FLAG, "1")
    calls, renders, measurements, answers = [], [], [], {}

    def render(prompt, seed):
        renders.append((prompt, seed))
        path = tmp_path / f"{prompt}.png"
        Image.new("RGB", (4, 4), (seed % 256, len(renders), 0)).save(path)
        return file_pin(path)

    def decide(images, state, questions):
        assert "evening" in state and set(questions) == {"useful"}
        before, after = [Path(image.record.path).stem for image in images]
        assert before == after.split("-")[0]
        calls.append(after)
        return None if answers[after] is None else {"useful": answers[after]}

    def collect(scores, *, limit=2, attempts=None):
        teaching = []
        for seed, scene in enumerate(dict.fromkeys(key.split("-")[0] for key in scores)):
            options = [{"positive": key, "explicit": f"cue {key}"} for key in scores if key.startswith(scene + "-")]
            teaching.append({"id": scene, "neutral": scene, "seed": seed, "framing": "wide", "treatments": options})

        def measure(off, on, baseline):
            name = Path(on["path"]).stem
            measurements.append(name)
            row = {"original": .1, "matched": .9, "quality": .9, "case": .8,
                       "baseline_structure": "pass", "candidate_structure": "pass"}
            value = scores[name]
            return row | (value if isinstance(value, dict) else {"boss": value})

        out = SimpleNamespace(root=tmp_path, image=render, judge=SimpleNamespace(_decide=decide),
                              runtime=SimpleNamespace(identity={"model": "fixture"}))
        spec = {"vibe": "evening", "teaching": teaching}
        reader = SimpleNamespace(single=lambda _: {"effect": .1, "broken": 0., "structure": "pass"}, measure=measure)
        with ThreadPoolExecutor(1) as pool:
            return regime.collect(out, spec, pool, reader, attempts, limit=limit)

    return SimpleNamespace(collect=collect, calls=calls, renders=renders, measurements=measurements, answers=answers)


def test_review_pauses_then_replaces_same_and_other_scene_without_new_renders(trial, tmp_path, monkeypatch):
    scores = {"a-first": .95, "a-alternative": .69, "b-clear": .65, "c-first": .83,
              "c-unanswered": {"boss": None, "case": None}}
    trial.answers.update({"a-first": .25, "a-alternative": .75, "b-clear": None, "c-first": .1})
    with pytest.raises(RuntimeError, match="unmeasured"):
        trial.collect(scores)
    progress = tmp_path / "teacher-rounds.json"
    original = read(progress)["kept"]
    assert list(original) == ["a", "c"] and not (tmp_path / "teachers.json").exists()
    assert trial.calls[-1] == "b-clear"
    trial.answers["b-clear"] = 1.
    monkeypatch.delenv(FLAG)  # A continuation keeps its saved policy.
    result = trial.collect(scores)
    assert result["selection"]["review"] == "paired-review-v1"
    assert result["admitted"] == original and result["admission_sha256"] == file_hash(progress)
    assert result["review_sha256"] == file_hash(tmp_path / "teacher-review.json")
    assert list(result["kept"]) == ["a", "b"]
    assert [row["chosen"] for row in result["record"]] == ["a-alternative", "b-clear", None]
    assert [row["chosen"] for row in read(progress)["record"]] == ["a-first", None, "c-first"]
    for scene, target in result["kept"].items():
        assert target["explicit"] == "cue " + target["positive"]
        assert target["seed"] == {"a": 0, "b": 1}[scene]
        for side in ("neutral", "positive"):
            path = tmp_path / (target[side] + ".png")
            assert target[side + "_image"] == {"path": str(path), "sha256": file_hash(path)}
    assert trial.collect(scores) == result
    (tmp_path / "teachers.json").unlink()  # Lost publication after the final judgment.
    assert trial.collect(scores) == result
    assert trial.calls.count("b-clear") == 2 and len(trial.calls) == 5
    assert len(trial.renders) == 8 and trial.measurements == list(scores)


@pytest.mark.parametrize("incumbent,challenger", [(.26, .99), (.2, .74)])
def test_review_retains_uncertain_and_excludes_hard_failures(trial, incumbent, challenger):
    scores = {"a-first": .91, "a-alternative": .6, "a-off": {"boss": .99, "original": .36},
              "a-damaged": {"boss": .99, "quality": .49}, "a-structure": {"boss": .99, "candidate_structure": "fail"},
              "a-wrong": {"boss": .99, "matched": .49}, "a-nochange": .1, "a-unknown": {"boss": .99, "case": None}}
    trial.answers.update({"a-first": incumbent, "a-alternative": challenger})
    result = trial.collect(scores, limit=1)
    assert result["kept"] == result["admitted"]
    assert trial.calls[0] == "a-alternative" and set(trial.calls) <= set(trial.answers)


def test_review_preserves_custom_budget_and_fixed_round_slot_order(trial):
    scores = {f"s{i}-original": .8 + i / 100 for i in range(8)}
    scores["s3-new"] = .6
    trial.answers.update({"s3-original": 0., "s3-new": 1.})
    result = trial.collect(scores, limit=8, attempts=1)
    assert list(result["kept"]) == list(result["admitted"]) == [f"s{i}" for i in reversed(range(8))]
    assert result["kept"]["s3"]["positive"] == "s3-new"
    assert trial.collect(scores, limit=8, attempts=1) == result
    assert trial.calls == ["s3-new", "s3-original"]
    with pytest.raises(ValueError, match="specification"):
        trial.collect(scores, limit=7, attempts=1)


def test_reviewed_prompt_and_seed_reach_both_native_paths(trial, regime, tmp_path, monkeypatch):
    import torch

    from lumen_studio.model_profiles import TURBO

    scores = {"a-first": .92, "a-reviewed": .64}
    trial.answers.update({"a-first": 0., "a-reviewed": 1.})
    inputs = {"a": 1., "a-reviewed": 3.}
    runtime = SimpleNamespace(
        identity={"model": "fixture"}, device="cpu", sampling=TURBO, close=lambda: None,
        mixer=SimpleNamespace(scales=lambda _: nullcontext()), noise=lambda *_: torch.zeros((2, 2)),
        scheduler=lambda n: SimpleNamespace(timesteps=range(n)),
        encode=lambda text: torch.tensor(inputs[text]), predict=lambda latent, t, embedding: latent + t + embedding,
        step=lambda scheduler, velocity, timestep, latent: latent + velocity)
    monkeypatch.setattr("lumen_studio.model_profiles.model_profile", lambda _: TURBO)
    monkeypatch.setattr("lumen_studio.provenance.model_identity", lambda _: runtime.identity)
    monkeypatch.setattr(regime, "open_runtime", lambda **kw: runtime)
    monkeypatch.setattr(regime, "LIMIT", 1)
    result = trial.collect(scores, limit=1)
    spec = {"vibe": "evening", "watched": [], "teaching": [{"id": "a", "neutral": "a", "seed": 0, "framing": "wide",
                "treatments": [{"positive": key, "explicit": f"cue {key}"} for key in scores]}]}
    monkeypatch.setattr(regime, "current_spec", lambda *a, **kw: spec)
    monkeypatch.setattr(regime.StudyJudge, "_decide", lambda *a: pytest.fail("repeated judgment"))
    with monkeypatch.context() as prepare:
        prepare.setenv("ANIMA_REGIME_TEACHERS_ONLY", "1")
        for operation in ("add_boss_scenes", "fit"):
            prepare.setattr(regime, operation, lambda *a, **kw: pytest.fail("started target capture or training"))
        regime.run(tmp_path, spec["vibe"])
        page = (tmp_path / "teachers.html").read_text()
        assert "a-reviewed" in page and "a-first" in page and "data:image/" in page
        assert not (tmp_path / "targets").exists()

    def check(out, cache, *args, **kwargs):
        assert len(cache) == 2 * TURBO.steps
        for row in cache:
            assert row["row"]["selection"]["positive"]["output"] == dict(
                result["kept"]["a"]["positive_image"], prompt="a-reviewed", seed=0)
            torch.testing.assert_close(row["positive"] - row["neutral"], torch.full((2, 2), 2.))
        raise StopIteration("checked native targets")

    monkeypatch.setattr(regime, "fit", check)
    with pytest.raises(StopIteration, match="checked native targets"):
        regime.run(tmp_path, spec["vibe"])
    assert (tmp_path / "teachers.html").read_text() == page


@pytest.mark.parametrize("change", ["image", "review", "missing", "admitted", "gallery", "kept", "progress"])
def test_saved_review_fails_closed_on_tamper(trial, tmp_path, change):
    scores = {"a-old": .85, "a-new": .7}
    trial.answers.update({"a-old": .1, "a-new": 1.})
    trial.collect(scores, limit=1)
    trial.answers.clear()
    path = tmp_path / "teachers.json"
    journal = tmp_path / "teacher-review.json"
    if change == "image":
        (tmp_path / "a-old.png").write_bytes(b"changed")
    elif change == "missing":
        journal.unlink()
    elif change == "review":
        atomic_json(journal, dict(read(journal), readings=[]))
    elif change == "progress":
        (tmp_path / "teacher-rounds.json").unlink()
    else:
        saved = read(path)
        if change == "gallery":
            saved["record"][0]["chosen"] = "a-old"
        else:
            saved[change]["a"]["positive"] = "tampered"
        atomic_json(path, saved)
    with pytest.raises(ValueError):
        trial.collect(scores, limit=1)
    assert trial.calls == ["a-new", "a-old"]


def test_review_cannot_change_existing_or_frozen_runs(regime, tmp_path, monkeypatch):
    monkeypatch.setenv(FLAG, "yes")
    with pytest.raises(ValueError, match="0 or 1"):
        regime.review_policy(tmp_path)
    monkeypatch.setenv(FLAG, "1")
    with pytest.raises(ValueError, match="ordinary"):
        regime.review_policy(tmp_path, frozen=True)
    atomic_json(tmp_path / "teachers.json", {"kept": {}})
    with pytest.raises(ValueError, match="fresh run"):
        regime.review_policy(tmp_path)
    assert not (tmp_path / "teacher-review-policy.json").exists()


def test_review_cannot_be_disabled_after_start(trial, monkeypatch):
    scores = {"a-first": .8}
    assert trial.collect(scores, limit=1)["kept"]["a"]["positive"] == "a-first"
    monkeypatch.setenv(FLAG, "0")
    with pytest.raises(ValueError, match="policy changed"):
        trial.collect(scores, limit=1)
    assert not trial.calls

"""Offline fixtures for the same scene writer, reader and collector used by the native trainer."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from lumen_studio.contracts import atomic_json, digest
from lumen_studio.study import scene_prompts as writer, teaching_profiles as profiles
from lumen_studio.study.outputs import Outputs, read, Unmeasured


@pytest.fixture
def regime(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "research/vibe-regime"))
    monkeypatch.delenv("ANIMA_REGIME_REVIEW_TEACHERS", raising=False)
    monkeypatch.setattr(writer.time, "sleep", lambda _: None)
    import regime
    return regime


GLASSES = "Round wire-frame glasses"
WATER = "Watercolor painting"


def scenes(settings, inputs, **kwargs):
    assert inputs["split"] != "teaching"
    subject = "adult in a winter coat" if profiles.for_phrase(inputs["idea"]) == profiles.GLASSES else "oak tree"
    return "fixture", dict(scenes=[dict(id=s["id"], neutral=f"{subject} in {s['id']}") for s in inputs["scenes"]])


@pytest.mark.parametrize("vibe,profile,conflict", [
    (GLASSES, profiles.GLASSES, "unobstructed nose bridge"),
    ("round wire frame glasses", profiles.GLASSES, "clear bridge of the nose"),
    (WATER, profiles.WATERCOLOR, "in a sketchbook"),
    ("Watercolour", profiles.WATERCOLOR, "sheet of paper"),
])
def test_only_the_edit_is_added_to_a_neutral_scene(regime, tmp_path, vibe, profile, conflict):
    retries = []

    def ask(settings, inputs):
        model, batch = scenes(settings, inputs)
        if not retries:
            batch["scenes"][0]["neutral"] += " " + conflict
        retries.append(inputs)
        return model, batch

    grid = writer.load_spec(tmp_path, vibe, ask=ask, teaching_scenes=8)
    assert grid["prompt_writer"]["teaching_profile"] == profile
    assert "validation_retry" in retries[1]
    for split in writer.GROUPS:
        for row in grid[split]:
            assert row["framing"] in profiles.FRAMINGS[profile]
            assert conflict not in row["neutral"]
            if split == "teaching":
                captions = [t["positive"] for t in row["treatments"]]
                assert len(set(captions)) == 3
                assert all(text.startswith(row["neutral"] + ", ") for text in captions)
                assert all("paper" not in t and "sketchbook" not in t for t in captions)
            else:
                assert "treatments" not in row
    assert writer.load_spec(tmp_path, vibe, ask=lambda *_: pytest.fail("called writer on resume")) == grid
    grid["teaching"][0]["treatments"][0]["positive"] = "different scene"
    grid["teaching_sha256"] = digest(grid["teaching"])
    atomic_json(tmp_path / "spec.json", grid)
    with pytest.raises(ValueError, match="fixed scene"):
        writer.load_spec(tmp_path, vibe)


def test_held_out_rewrite_retries_a_conflict_without_inspecting_treatments(regime, tmp_path, monkeypatch):
    grid = writer.load_spec(tmp_path, GLASSES, ask=scenes)
    anchor = grid["search"][0]
    calls = []

    def rewrite(settings, inputs, **kwargs):
        calls.append(inputs)
        text = "bare face" if len(calls) == 1 else "older adult in a blue coat"
        return "fixture", dict(scenes=[dict(id=anchor["id"], neutral=text)])

    monkeypatch.setattr(writer, "request_batch", rewrite)
    assert writer.rewrite_baseline(tmp_path, grid, anchor, [anchor["neutral"]]) == "older adult in a blue coat"
    assert len(calls) == 2 and all("treatments" not in call for call in calls)


@pytest.mark.parametrize("vibe", [GLASSES, WATER])
def test_every_dimension_is_required_even_in_optional_review(regime, vibe):
    import teacher_checks as checks
    from teacher_selection import qualifies

    profile = profiles.for_phrase(vibe)
    scores = dict.fromkeys(checks.CHECKS[profile], 1.)
    option = dict(original=.1, boss=.75, quality=.9, matched=.98, reading_status="measured",
                  baseline_structure="pass", candidate_structure="pass", checks=scores)
    assert qualifies(option, profile=profile)
    assert not qualifies(dict(option, boss=.74), minimum_score=0, profile=profile)
    for key in scores:
        partial = scores.copy()
        del partial[key]
        assert not qualifies(dict(option, checks=partial), profile=profile)
        for value in (None, True, float("nan"), float("inf"), -1, .74, 1.1):
            assert not qualifies(dict(option, checks={**scores, key: value}), profile=profile)
        assert checks.verdict(profile, {**scores, key: .5}) == key
    assert not qualifies(dict(option, checks=None), profile=profile)
    assert qualifies(dict(option, checks=None, boss=.55), minimum_score=.5)  # historical runs


def trial(regime, tmp_path, vibe, evaluate):
    grid = writer.load_spec(tmp_path, vibe, ask=scenes, teaching_scenes=8)
    generated, judged = {}, []

    def render(prompt, seed, **kwargs):
        return Image.new("RGB", (12, 12), (len(generated), 1, 2))

    runtime = SimpleNamespace(identity={"model": "fixture"}, render=render,
                              mixer=SimpleNamespace(scales=lambda _: nullcontext()))
    outputs = Outputs(tmp_path, runtime, vibe, {})

    def image(prompt, seed):
        generated[prompt, seed] = outputs.image(prompt, seed)
        return generated[prompt, seed]

    def decide(images, state, questions):
        prompts = [next(p for (p, s), ref in generated.items() if ref.path == im.record.path) for im in images]
        if "effect" in questions:
            return dict(effect=.9 if "," in prompts[0] else .1)
        if "matched" in questions:
            return dict(matched=.95)
        assert len(prompts) == 2 and prompts[1].startswith(prompts[0])
        judged.append(prompts)
        return evaluate(prompts, dict.fromkeys(questions, .9))

    out = SimpleNamespace(root=tmp_path, runtime=runtime, image=image, judge=SimpleNamespace(_decide=decide),
                          integrity=SimpleNamespace(check=lambda _: dict(status="pass")),
                          drawing=SimpleNamespace(broken=lambda _: .05))
    reader = regime.SceneReader(out, regime.questions.build(vibe))

    def collect():
        with ThreadPoolExecutor(1) as pool:
            return regime.collect(out, grid, pool, reader, batch_size=2, limit=2)

    return SimpleNamespace(collect=collect, generated=generated, judged=judged, grid=grid, reader=reader)


@pytest.mark.parametrize("vibe,bad", [(GLASSES, "face_size"), (WATER, "direct_view")])
def test_collector_chooses_only_an_intact_pair_and_replays_it(regime, tmp_path, vibe, bad):
    def evaluate(prompts, scores):
        if prompts[1] != profiles.treatments(profiles.for_phrase(vibe), prompts[0])[1]["positive"]:
            scores[bad] = .2
        return scores

    run = trial(regime, tmp_path, vibe, evaluate)
    result = run.collect()
    assert run.reader.teaching_profile is None
    assert len(run.judged) == 6 and len(run.generated) == 8
    for row in result["record"]:
        assert [o["check_reason"] for o in row["options"]] == [bad, "pass", bad]
        pair = result["kept"][row["scene"]]
        assert pair["positive"] == row["options"][1]["positive"]
        for side in ("neutral", "positive"):
            assert pair[side + "_image"]["sha256"] == run.generated[pair[side], pair["seed"]].sha256
    assert run.collect() == result and len(run.judged) == 6


@pytest.mark.parametrize("recover", [True, False])
def test_empty_batch_changes_recipe_once_never_lowers_threshold(regime, tmp_path, monkeypatch, recover):
    import teacher_extension
    monkeypatch.setattr(teacher_extension, "request_batch", scenes)

    def evaluate(prompts, scores):
        if not recover or "extra" not in prompts[0]:
            scores["pigment"] = .1
        return scores

    run = trial(regime, tmp_path, WATER, evaluate)
    if recover:
        result = run.collect()
        assert len(result["kept"]) == 2
        assert all(name.startswith("teaching-extra") for name in result["kept"])
        assert run.collect() == result
    else:
        for _ in range(2):
            with pytest.raises(RuntimeError, match="0/2 teaching pairs qualified at the fixed 75%"):
                run.collect()
        assert not (tmp_path / "teachers.json").exists()
    progress = read(tmp_path / "teacher-rounds.json")
    assert len(run.generated) == 16 and len(run.judged) == 12
    assert progress["selection"]["minimum_score"] == .75 and "admission" not in progress
    extra = read(tmp_path / "teacher-extension.json")["batches"]
    assert len(extra) == 1
    for scene in extra[0]["scenes"]:
        assert scene["treatments"] == profiles.treatments(profiles.WATERCOLOR, scene["neutral"], revised=True)


def test_missing_evidence_retries_the_exact_pair_without_rewriting(regime, tmp_path):
    ready = False
    run = trial(regime, tmp_path, GLASSES, lambda _, scores: scores if ready else None)
    with pytest.raises(Unmeasured):
        run.collect()
    assert len(run.generated) == 8 and not (tmp_path / "teacher-extension.json").exists()
    ready = True
    result = run.collect()
    assert len(result["kept"]) == 2 and len(run.generated) == 8 and len(run.judged) == 12
    result["record"][0]["options"][0]["checks"]["fitted"] = .1
    atomic_json(tmp_path / "teachers.json", result)
    with pytest.raises(ValueError, match="admission decisions"):
        run.collect()


@pytest.mark.parametrize("change", ["seed", "caption", "receipt", "image", "duplicate"])
def test_resumed_teachers_are_bound_to_the_actual_inputs(regime, tmp_path, change):
    run = trial(regime, tmp_path, GLASSES, lambda _, scores: scores)
    receipt = run.collect()
    row = receipt["record"][0]
    winner = receipt["kept"][row["scene"]]
    option = row["options"][0]
    image = Path(option["image"]["path"])
    if change == "seed":
        row["seed"] = winner["seed"] = 99
    elif change == "caption":
        option["positive"] = winner["positive"] = "other caption"
    elif change == "receipt":
        atomic_json(image.parent / "render.json", {})
    elif change == "image":
        image.write_bytes(b"changed")
    else:
        receipt["record"].append(row)
    atomic_json(tmp_path / "teachers.json", receipt)
    with pytest.raises(ValueError):
        run.collect()

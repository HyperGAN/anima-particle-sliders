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
    for key in ("quality", "matched"):
        assert not qualifies({**option, key: .74}, minimum_score=0, profile=profile)
        assert qualifies({**option, key: .74})  # ordinary runs keep their own threshold
    for key in scores:
        partial = scores.copy()
        del partial[key]
        assert not qualifies(dict(option, checks=partial), profile=profile)
        for value in (None, True, float("nan"), float("inf"), -1, .74, 1.1):
            assert not qualifies(dict(option, checks={**scores, key: value}), profile=profile)
        assert checks.verdict(profile, {**scores, key: .5}) == key
    assert not qualifies(dict(option, checks=None), profile=profile)
    assert qualifies(dict(option, checks=None, boss=.55), minimum_score=.5)  # historical runs


def trial(regime, tmp_path, vibe, evaluate, *, baseline=lambda _: .1, batch_size=2, limit=2):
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
            return dict(effect=.9 if "," in prompts[0] else baseline(prompts[0]))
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
            return regime.collect(out, grid, pool, reader, batch_size=batch_size, limit=limit)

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


@pytest.mark.parametrize("change", ["seed", "caption", "receipt", "image", "duplicate", "baseline"])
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
    elif change == "baseline":
        row["baseline"]["effect"] = .9
    else:
        receipt["record"].append(row)
    atomic_json(tmp_path / "teachers.json", receipt)
    with pytest.raises(ValueError):
        run.collect()


def test_one_unmeasured_option_in_a_rejected_scene_retries_the_same_images(regime, tmp_path):
    ready = False

    def evaluate(prompts, scores):
        if "teaching-01" in prompts[0]:
            return scores
        if prompts[1] == profiles.treatments(profiles.GLASSES, prompts[0])[0]["positive"]:
            return scores if ready else None
        return dict(scores, fitted=.5)

    run = trial(regime, tmp_path, GLASSES, evaluate)
    for _ in range(2):
        with pytest.raises(Unmeasured, match="unmeasured"):
            run.collect()
        assert len(run.generated) == 8 and not (tmp_path / "teacher-extension.json").exists()
    ready = True
    assert len(run.collect()["kept"]) == 2
    assert len(run.generated) == 8 and len(run.judged) == 8


def test_a_partial_success_cannot_mask_subsequent_empty_batches(regime, tmp_path, monkeypatch):
    import teacher_extension
    monkeypatch.setattr(teacher_extension, "request_batch", scenes)

    def evaluate(prompts, scores):
        return scores if "teaching-01" in prompts[0] else dict(scores, coverage=.25)

    run = trial(regime, tmp_path, WATER, evaluate)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="1/2 teaching pairs qualified at the fixed 75%"):
            run.collect()
        saved = read(tmp_path / "teacher-rounds.json")
        assert len(saved["record"]) == 5 and len(saved["kept"]) == 1
        assert len(run.generated) == 20 and "admission" not in saved
        assert not (tmp_path / "teachers.json").exists()


def test_fixed_seed_identity_across_extra_scenes(regime, tmp_path, monkeypatch):
    import teacher_extension
    monkeypatch.setattr(teacher_extension, "request_batch", scenes)
    run = trial(regime, tmp_path, WATER, lambda p, s: s if "extra" in p[0] else dict(s, washes=.5))
    run.collect()
    path = tmp_path / "teacher-extension.json"
    extension = read(path)
    batch, = extension["batches"]
    batch["scenes"][0]["seed"] = run.grid["teaching"][0]["seed"]
    batch["sha256"] = digest(batch["scenes"])
    atomic_json(path, extension)
    with pytest.raises(ValueError, match="distinct seeds"):
        run.collect()


def test_missing_start_preserves_the_other_start(regime, tmp_path):
    ready = False
    run = trial(regime, tmp_path, GLASSES, lambda _, scores: scores,
                baseline=lambda p: .1 if ready or "teaching-01" in p else None)
    for _ in range(2):
        with pytest.raises(Unmeasured, match="Starting images"):
            run.collect()
        assert len(run.generated) == 2 and not run.judged
        saved = read(tmp_path / "teacher-rounds.json")
        assert len(saved["starting_images"]) == len(saved["unmeasured_starts"]) == 1
    ready = True
    assert len(run.collect()["kept"]) == 2
    assert len(run.generated) == 8 and len(run.judged) == 6


def test_small_trickle_of_passes_does_not_remove_the_total_start_budget(regime, tmp_path, monkeypatch):
    import teacher_extension
    monkeypatch.setattr(teacher_extension, "request_batch", scenes)
    seen = {}

    def evaluate(prompts, scores):
        position = seen.setdefault(prompts[0], len(seen))
        return scores if position % 3 == 0 else dict(scores, background=.5)

    run = trial(regime, tmp_path, WATER, evaluate, batch_size=8, limit=8)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="6/8 teaching pairs qualified at the fixed 75%"):
            run.collect()
        assert len(run.generated) == 64
        saved = read(tmp_path / "teacher-rounds.json")
        assert len(saved["record"]) == 16 and len(saved["kept"]) == 6
        assert not saved["starting_images"] and not (tmp_path / "teachers.json").exists()


def test_paired_review_can_only_consider_qualifying_substitutes(regime, tmp_path, monkeypatch):
    import paired_review

    def evaluate(prompts, scores):
        return scores if "thin round" in prompts[1] else dict(scores, face_size=.5)

    run = trial(regime, tmp_path, GLASSES, evaluate)
    saved = run.collect()
    offered = []

    def inspect(out, vibe, pairs, images, **options):
        offered.extend(pairs)
        atomic_json(tmp_path / "teacher-review.json", {})
        return [pair for pair in pairs if pair.kept]

    monkeypatch.setattr(paired_review, "review_candidates", inspect)
    result = paired_review.review(run.reader.out, saved, {s["id"]: s for s in run.grid["teaching"]}, replay=False)
    assert len(offered) == 2 and all(p.kept and p.option == 0 for p in offered)
    assert result["kept"] == saved["kept"]

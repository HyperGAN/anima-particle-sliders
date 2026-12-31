"""Exercise matched directional selection without a model, image provider or online judge."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from lumen_studio.contracts import atomic_json
from lumen_studio.study import directional_edits as edits, scene_questions, teaching_profiles
from lumen_studio.study.outputs import Outputs, Unmeasured, read


@pytest.fixture
def regime(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "research/vibe-regime"))
    monkeypatch.delenv("ANIMA_REGIME_REVIEW_TEACHERS", raising=False)
    import regime
    return regime


def policy(phrase):
    return dict(vibe=phrase, prompt_writer=dict(edit_policy=edits.POLICY))


@pytest.mark.parametrize("phrase", ["round wire-frame glasses", "watercolor painting"])
def test_new_policy_cannot_replace_fixed_teaching_checks(phrase):
    grid = policy(phrase)
    original = scene_questions.build(phrase)
    grid["prompt_writer"]["teaching_profile"] = teaching_profiles.for_phrase(phrase)
    assert edits.questions(grid, original) is original
    assert edits.questions({"vibe": phrase}, original) is original
    with pytest.raises(ValueError):
        edits.enabled({"prompt_writer": {"edit_policy": "unknown"}})


@pytest.mark.parametrize("before,headroom,after,direction,expected", [
    (.35, 0., .75, .75, True),
    (.350001, 0., 1., 1., False),
    (.5, .75, .85, .75, True),
    (.5, .75, .849999, .75, False),
    (.5, .74, 1., 1., False),
    (.5, 1., 1., .74, False),
    (.500001, 1., 1., 1., False),
    (.25, 1., .95, 0., False),
    (.1, 1., .74, 1., False),
    (.1, None, 1., 1., False),
    (.1, True, 1., 1., False),
    (.1, 1., .96, float("nan"), False),
])
def test_graded_controls_require_evidence_and_real_gain(regime, before, headroom, after, direction, expected):
    from teacher_selection import qualifies

    option = dict(reading_status="measured", original=before, boss=after, headroom=headroom,
                  direction=direction, quality=.9, matched=.9, baseline_structure="pass", candidate_structure="pass")
    assert qualifies(option, minimum_score=0, directional=True) == expected
    if before > .35:
        assert not qualifies(option)
    for key in ("direction", "headroom", "matched", "quality", "boss", "original"):
        assert not qualifies(option | {key: None}, directional=True)
    assert not qualifies(dict(option, matched=.49), directional=True)
    assert not qualifies(dict(option, candidate_structure="fail"), directional=True)
    assert not qualifies(dict(option, reading_status="unmeasured"), directional=True)


def trial(regime, root, phrase, *, before=.5):
    spec = policy(phrase)
    spec["teaching"] = [dict(id=f"teaching-{i:02d}", neutral=f"A linen coat on hook {i}", seed=i,
                             framing="front view", treatments=[dict(positive=f"Coat {i}, weave {j}") for j in range(3)])
                        for i in range(1, 5)]
    asked = edits.questions(spec, scene_questions.build(phrase))
    refs, calls = {}, []
    scores = [(.99, .52, 1.), (.90, .95, .95), (1., 1., .5)]
    runtime = SimpleNamespace(identity={"model": "fixture"}, mixer=SimpleNamespace(scales=lambda _: nullcontext()),
                              render=lambda *a, **kw: Image.new("RGB", (12, 12), (len(refs), 1, 2)))
    cache = Outputs(root, runtime, phrase, {})

    def image(prompt, seed):
        ref = cache.image(prompt, seed)
        refs[ref.path] = (seed, int(prompt[-1]) if "weave" in prompt else None)
        return ref

    def decide(images, state, questions):
        assert phrase in state
        idx, j = refs[images[-1].record.path]
        calls.append((idx, j, tuple(questions)))
        if "effect" in questions:
            assert set(questions) == {"effect", "headroom"}
            return dict(effect=before if j is None else scores[j][0], headroom=1.)
        assert set(questions) == {"matched", "direction"}
        assert refs[images[0].record.path] == (idx, None)
        return dict(matched=scores[j][1], direction=scores[j][2])

    out = SimpleNamespace(root=root, runtime=runtime, image=image, judge=SimpleNamespace(_decide=decide),
                          integrity=SimpleNamespace(check=lambda _: dict(status="pass")),
                          drawing=SimpleNamespace(broken=lambda _: .05))
    reader = regime.SceneReader(out, asked)

    def collect():
        with ThreadPoolExecutor(1) as pool:
            return regime.collect(out, spec, pool, reader, limit=2, batch_size=2, attempts=1)

    return SimpleNamespace(reader=reader, collect=collect, calls=calls, scores=scores, spec=spec)


@pytest.mark.parametrize("phrase", ["more detail on the coat", "fewer details on the coat"])
def test_native_collector_rewards_matched_delta_and_checks_replay(regime, tmp_path, phrase):
    run = trial(regime, tmp_path, phrase)
    result = run.collect()
    assert result["selection"]["edit_policy"] == edits.POLICY and "admission" not in result
    assert len(run.calls) == 14  # Two controls, six candidates and six pair calls.
    assert result == run.collect() and len(run.calls) == 14
    for key, pair in result["kept"].items():
        assert pair["positive"] == f"Coat {pair['seed']}, weave 1"
        row, = (row for row in result["record"] if row["scene"] == key)
        assert row["options"][2]["case"] == 0.
    result["record"][0]["options"][1]["headroom"] = 0.
    atomic_json(tmp_path / "teachers.json", result)
    with pytest.raises(ValueError, match="OFF reading"):
        run.collect()


def test_incomplete_direction_pauses_on_same_images(regime, tmp_path):
    run = trial(regime, tmp_path, "simplify the coat")
    run.scores[:] = [(1., 1., None)] * 3
    with pytest.raises(Unmeasured):
        run.collect()
    assert not (tmp_path / "teachers.json").exists()
    progress = read(tmp_path / "teacher-rounds.json")
    run.scores[:] = [(.9, 1., 1.)] * 3
    result = run.collect()
    assert [r["neutral"] for r in result["record"]] == [r["neutral"] for r in progress["record"]]
    assert len(result["kept"]) == 2


def test_midpoint_reservation_requires_a_gradual_edit_and_retains_seed(regime, tmp_path, monkeypatch):
    run = trial(regime, tmp_path, "more detail")
    scene = run.spec["teaching"][0]
    case = run.reader.baseline_case(scene, 1, 0)
    assert case["seed"] == scene["seed"] and case["baseline"]["effect"] == .5
    ready = iter((0., .75))
    monkeypatch.setattr(run.reader, "single", lambda _: dict(case["baseline"], headroom=next(ready)))
    assert run.reader.baseline_case(scene, 2, 0)["seed"] == scene["seed"] + 104729
    legacy = regime.SceneReader(run.reader.out, scene_questions.build("more detail"))
    monkeypatch.setattr(legacy, "single", lambda _: dict(effect=.5, broken=0., structure="pass"))
    with pytest.raises(RuntimeError, match="No intact"):
        legacy.baseline_case(scene, 1, 0)


def test_reserved_profile_cannot_disappear():
    with pytest.raises(ValueError, match="retain"):
        edits.enabled(policy("watercolor painting"))


@pytest.mark.parametrize("change,status,working", [
    ({}, "pass", 1),
    (dict(direction=0.), "fail", 0),
    (dict(direction=.5), "fail", 0),
    (dict(boss=.8), "fail", 0),
    (dict(direction=None), "unmeasured", None),
    (dict(headroom=None), "unmeasured", None),
    (dict(headroom=0.), "fail", None),
])
def test_native_search_agrees_with_teacher_direction(regime, change, status, working):
    rules = dict(minimum_effect=.75, minimum_clear=1, minimum_working=1)
    row = dict(baseline_structure="pass", candidate_structure="pass", boss=.9, original=.5,
               quality=1., matched=1., direction=1., headroom=1.)
    selection = regime.clarity_panel({"a": row | change}, rules)
    assert selection["status"] == status and selection["working"] == working
    assert selection["clear"] == working and selection["useful"] == working
    legacy = {k: v for k, v in row.items() if k not in {"headroom", "direction"}}
    assert regime.clarity_panel({"a": legacy}, rules)["status"] == "pass"
    assert regime.clarity_panel({"a": row, "b": legacy}, rules)["status"] == "unmeasured"
    two = regime.clarity_panel({"a": row, "b": dict(row, direction=0.)}, rules)
    assert two["useful"] == .5 and two["working"] == 1


@pytest.mark.parametrize("amount", [.1, .5, .9], ids=["sparse", "intermediate", "detailed"])
def test_same_start_on_two_independent_detail_requests(regime, tmp_path, amount):
    """Script the same material on both directions and verify the rendered inputs match."""
    states = {}
    for label, before in (("more", amount), ("fewer", round(1. - amount, 2))):
        root = tmp_path / label
        run = trial(regime, root, f"{label} details on the coat", before=before)
        if before > .5:
            with pytest.raises(RuntimeError, match="Only 0/2"):
                run.collect()
            report = read(root / "teacher-rounds.json")
            assert not report["kept"] and not (root / "teachers.json").exists()
            assert all(row["starting_status"] == "rejected" and not row["options"] for row in report["record"])
        else:
            report = run.collect()
            assert len(report["kept"]) == 2
            assert all(pair["positive"].endswith("weave 1") for pair in report["kept"].values())
        states[label] = [(row["scene"], row["seed"], row["neutral"]["sha256"]) for row in report["record"]]
    assert states["more"] == states["fewer"]


def test_no_relaxation_after_a_wrong_way_batch(regime, tmp_path, monkeypatch):
    run = trial(regime, tmp_path, "fewer details on the coat")
    run.scores[:] = [(1., 1., 0.)] * 3
    extension = []

    def fresh(*args):
        extension.append(True)
        return [dict(row, seed=row["seed"] + 100, id="teaching-extra-" + row["id"]) for row in run.spec["teaching"][:2]]

    monkeypatch.setattr(regime, "next_scenes", fresh)
    with ThreadPoolExecutor(1) as pool, pytest.raises(RuntimeError, match="fixed 75%"):
        regime.collect(run.reader.out, run.spec, pool, run.reader, limit=2, batch_size=2)
    progress = read(tmp_path / "teacher-rounds.json")
    assert extension == [True] and len(progress["record"]) == 4
    assert not progress["kept"] and progress["selection"]["minimum_score"] == .75
    assert "admission" not in progress and not (tmp_path / "teachers.json").exists()


@pytest.mark.parametrize("mode", ["turbo", "non-turbo"])
def test_new_neutral_guidance_does_not_exclude_the_starting_property(tmp_path, mode, monkeypatch):
    from lumen_studio.study import scene_prompts

    monkeypatch.delenv("ANIMA_REGIME_SCENES", raising=False)
    writer = dict(provider="fixture", model="fixture", edit_policy=edits.POLICY)
    provider = SimpleNamespace(writer=writer)

    class Interrupted(Exception):
        pass

    def check(grid, root, settings, ask):
        neutral = settings.get("neutral_instructions", settings["instructions"])
        assert edits.START in neutral
        assert "exclude its visible cues" not in neutral
        assert "earlier stages of the same effect" not in neutral
        assert "as an exclusion" not in neutral
        if mode == "non-turbo":
            assert settings["instructions"] == scene_prompts.NON_TURBO_TREATMENTS
        raise Interrupted()

    monkeypatch.setattr(scene_prompts, "author_scenes", check)
    for _ in range(2):
        with pytest.raises(Interrupted):
            scene_prompts.load_spec(tmp_path, "fewer details", provider=provider, sampling_profile=SimpleNamespace(mode=mode))
        receipt = read(tmp_path / "prompt-rewrites" / "writer.json")
        assert receipt["writer"]["edit_policy"] == edits.POLICY

"""Regression cases for unattended qualification, replacement and checkpoint selection."""

from types import SimpleNamespace
import json
import re

import pytest

from lumen_studio.contracts import atomic_json
from lumen_studio.study.outputs import Unmeasured, read
from lumen_studio.study.teachers import collect
from lumen_studio.study.training import rate_candidates, select_checkpoint, arm_path
from lumen_studio.vibe_integrity import FrameIntegrity


class RenderFixture:
    def __init__(self, root):
        self.root = root
        self.runtime = SimpleNamespace(identity={"model": "fixture"})
        self.rubric = {}
        self.calls = []

    def image(self, prompt, seed):
        self.calls.append((prompt, seed))
        return (prompt, seed)

    def score(self, record):
        prompt, seed = record
        score = 0.9 if prompt.startswith("treatment") else 0.1
        status = (
            "fail"
            if prompt == "neutral adult" and seed == 11
            else "unmeasured"
            if prompt == "treatment unresolved"
            else "pass"
        )
        return {
            "output": {"path": "test", "sha256": "0" * 64},
            "judgment": {"score": score},
            "integrity": {"status": status},
        }


class DecisionFixture:
    """A judge that records every decision call and answers exactly one question at a time."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def _decide(self, images, state, questions):
        self.calls.append((state, dict(questions)))
        (name, question), = questions.items()
        assert question["type"] == "noul"
        return {name: self.answers[name]}


def test_broken_neutral_and_unknown_positive_cannot_enter_cache(tmp_path):
    outputs = RenderFixture(tmp_path)
    config = {
        "neutral_ceiling": 0.35,
        "teachers": [
            {
                "neutral": "neutral adult",
                "treatments": ["treatment unresolved", "treatment clear"],
                "seed": 11,
            }
        ],
    }
    result = collect(outputs, config, "demo", 1, 2)
    (row,) = result["rows"]
    assert row["positive"] == "treatment clear"
    assert row["seeds"] == [104740]
    assert ("treatment clear", 11) not in outputs.calls
    attempts = read(tmp_path / "teacher-decisions.json")
    assert len(attempts) == 2 and not attempts[0]["treatments"]
    assert len([r for r in attempts[1]["treatments"] if r["eligible"]]) == 1


def test_exhaustion_produces_an_explicit_incomplete_collection(tmp_path):
    config = {
        "neutral_ceiling": 0.35,
        "teachers": [
            {
                "neutral": "neutral adult",
                "treatments": ["treatment unresolved"],
                "seed": 11,
            }
        ],
    }
    with pytest.raises(Unmeasured, match="0 of 1"):
        collect(RenderFixture(tmp_path), config, "demo", 1, 2)
    assert (tmp_path / "teacher-decisions.json").is_file()
    assert not (tmp_path / "manifest.json").exists()


def test_screen_changes_one_rate_and_calibration_requires_final_checkpoint(tmp_path):
    rates = {"g": 0.001, "d": 0.01, "particle": 0.03}
    arms = list(rate_candidates(rates))
    assert arms[0] == rates and len(arms) == 7
    for candidate in arms[1:]:
        assert sum(candidate[k] != rates[k] for k in rates) == 1
    for step, score in zip((16, 32, 48, 64), (0.1, 0.3, 0.2, 0.0)):
        atomic_json(
            arm_path(tmp_path, rates) / "fit" / f"{step}.json",
            dict(step=step, status="pass", mean_gain=score),
        )
    assert select_checkpoint(tmp_path, rates, 64)["step"] == 64
    atomic_json(
        arm_path(tmp_path, rates) / "fit" / "64.json",
        dict(step=64, status="unmeasured", mean_gain=0.0),
    )
    with pytest.raises(Unmeasured, match="Final checkpoint"):
        select_checkpoint(tmp_path, rates, 64)


def test_calibration_requires_the_real_failure_examples(tmp_path, monkeypatch):
    detector = FrameIntegrity(tmp_path)
    monkeypatch.setattr(detector, "check", lambda _: {"status": "pass", "checks": {}})
    result = detector.calibrate()
    assert not result["passed"] and result["cases"]["broken"]["expected"] == "fail"
    assert result["cases"]["split"]["expected"] == "fail"


def test_integrity_measures_each_defect_in_its_own_decision_call():
    from lumen_studio.vibe_integrity import DEFECTS, _check

    judge = DecisionFixture(dict.fromkeys(DEFECTS, 0.0))
    result = _check(judge, object())
    assert result["status"] == "pass" and result["checks"] == judge.answers
    assert len(judge.calls) == len(DEFECTS)
    for state, questions in judge.calls:
        assert state == "Inspect the single finished image for visible rendering failures."
        assert len(questions) == 1 and next(iter(questions)) in DEFECTS


def test_integrity_escalates_a_banded_structure_to_individual_details():
    from lumen_studio.vibe_integrity import DEFECTS, STRUCTURE_DETAILS, _check

    answers = dict.fromkeys(DEFECTS, 0.0)
    answers["broken_structure"] = 0.6
    answers.update(dict.fromkeys(STRUCTURE_DETAILS, 0.0))
    answers["accidental_geometry"] = 0.9
    judge = DecisionFixture(answers)
    result = _check(judge, object())
    assert result["status"] == "fail"
    assert result["checks"]["broken_structure"] == 0.9
    assert result["structural_details"]["accidental_geometry"] == 0.9
    details = [questions for state, questions in judge.calls
               if state == "Inspect the candidate for specific visible drawing errors."]
    assert len(details) == len(STRUCTURE_DETAILS)
    for questions in details:
        assert len(questions) == 1 and next(iter(questions)) in STRUCTURE_DETAILS


def test_integrity_redecides_a_banded_defect_on_its_own():
    from lumen_studio.vibe_integrity import DEFECTS, _check

    answers = dict.fromkeys(DEFECTS, 0.0)
    answers["split_or_duplication"] = 0.55
    judge = DecisionFixture(answers)
    result = _check(judge, object())
    assert result["status"] == "unmeasured"
    redecisions = [questions for state, questions in judge.calls
                   if state == "Look at the actual visible structures before deciding."]
    assert len(redecisions) == 1
    assert len(redecisions[0]) == 1 and "split_or_duplication" in redecisions[0]


def test_watched_pair_measures_each_question_in_its_own_decision_call(tmp_path):
    from PIL import Image
    from particle_sliders.candidate_failure import FileRecord
    from lumen_studio.vibe_integrity import PAIR_STATE, PAIR_QUESTIONS, WATCHED_PAIR, FrameIntegrity

    judge = DecisionFixture({"intact": .9, "defect": .0})
    records = []
    for name in ("off", "on"):
        path = tmp_path / f"{name}.png"
        Image.new("RGB", (8, 8), "white").save(path)
        records.append(FileRecord.from_path(path))
    detector = FrameIntegrity(tmp_path)
    detector.judge = judge
    result = detector.watched_pair(*records)
    assert result["protocol"] == WATCHED_PAIR and result["status"] == "pass"
    assert len(judge.calls) == len(PAIR_QUESTIONS)
    for state, questions in judge.calls:
        assert state == PAIR_STATE
        assert len(questions) == 1 and next(iter(questions)) in PAIR_QUESTIONS


def test_adult_subjects_appear_only_in_generation_prompts():
    from lumen_studio.vibe_integrity import DEFECTS, STRUCTURE_DETAILS
    from lumen_studio.study.cli import arguments

    spec = json.loads(
        arguments(
            ["--vibe", "Final Boss", "--out", ".", "--model-dir", "."]
        ).spec.read_text()
    )
    age_question = re.compile(r"\b(adult|age|minor|child|underage|teen)\b", re.I)

    def adult_prompt(text):
        numeric_ages = [int(n) for n in re.findall(r"\b(\d+)-year-old\b", text, re.I)]
        return (
            bool(re.search(r"\badults?\b", text, re.I)) or bool(numeric_ages)
        ) and all(age >= 18 for age in numeric_ages)

    for concept in spec["concepts"].values():
        assert not age_question.search(json.dumps(concept["effect"]))
        for row in concept["teachers"]:
            assert all(
                adult_prompt(prompt) for prompt in (row["neutral"], *row["treatments"])
            )
    assert all(
        adult_prompt(row["prompt"])
        for panel in spec["validation"].values()
        for row in panel
    )
    assert not age_question.search(json.dumps([DEFECTS, STRUCTURE_DETAILS]))


def test_replay_requires_the_exact_confirmed_setting():
    from lumen_studio.study.replay import qualified_strength

    setting = dict(
        raw={"sha256": "f" * 64}, alpha=0.5, profile="late", gains=[0.5], sigmas=[1, 0]
    )
    final = dict(setting, status="pass", mean_gain=0.2)
    run = dict(selection="raw", ema_decay=None, strength=setting, confirmation=final)
    assert qualified_strength(run) == setting
    for change in (
        {"mean_gain": 0},
        {"status": "unmeasured"},
        {"alpha": 1.0},
        {"status": "fail"},
    ):
        with pytest.raises(ValueError, match="confirmation"):
            qualified_strength(dict(run, confirmation=final | change))


@pytest.mark.parametrize("gain", [None, -.1])
def test_confirmed_bound_objective_replays_without_positive_proxy_gain(gain):
    from lumen_studio.study.objectives import WORKING_BOSS
    from lumen_studio.study.replay import qualified_strength

    strength = dict(raw={"sha256": "final"}, alpha=1, profile="constant", gains=[1]*10,
                    sigmas=list(range(10, -1, -1)), objective=WORKING_BOSS, status="pass")
    final = dict(strength, mean_gain=gain, objective_score=.2)
    outcome = dict(selection="raw", ema_decay=None, strength=strength, confirmation=final)
    assert qualified_strength(outcome) == strength
    with pytest.raises(ValueError, match="confirmation"):
        qualified_strength(dict(outcome, confirmation=dict(final, objective_score=None)))


def test_failed_reserved_strength_stops_before_heldout_measurement():
    from lumen_studio.study.objectives import MATCHED_GAIN
    from lumen_studio.study.training import confirm

    with pytest.raises(Unmeasured, match="positive calibration"):
        confirm(SimpleNamespace(objective=MATCHED_GAIN), None, {}, dict(status="fail", mean_gain=1))


def test_final_rate_panel_is_checked_against_the_final_raw(tmp_path):
    rates = dict(g=.001, d=.002, particle=.03)
    arm = arm_path(tmp_path, rates)
    final = dict(raw={"sha256": "final"}, status="pass", mean_gain=.5)
    atomic_json(arm / "fit/64.json", final)
    atomic_json(arm / "fit-rate-panel.json", dict(final, status="unmeasured"))
    with pytest.raises(Unmeasured, match="original rate panel"):
        select_checkpoint(tmp_path, rates, 64)


@pytest.mark.parametrize("cursor_step", [64, 256])
@pytest.mark.parametrize("pending_fit", [False, True])
def test_screen_reuses_committed_fit_raw(tmp_path, monkeypatch, cursor_step, pending_fit):
    from dataclasses import asdict
    from lumen_studio.study import training

    rates = {"g": 0.001, "d": 0.002, "particle": 0.003}
    arm = arm_path(tmp_path, rates)
    attempt = arm / "attempts" / "fit"
    attempt.mkdir(parents=True)
    def pin(name):
        path = attempt / name
        path.write_text(name)
        return asdict(training.file_pin(path))
    raw = pin("RAW000064.safetensors")
    cursor = dict(step=cursor_step, full=pin(f"FULL{cursor_step:06d}.pt"), rates=rates)
    if cursor_step == 64:
        # An imported cursor may be the only receipt at the requested step.
        cursor["raw"] = raw
    else:
        atomic_json(arm / "updates/000064.json", {"step": 64, "raw": raw})
    atomic_json(arm / "cursor.json", cursor)
    next_step = cursor_step + 1
    next_full = pin(f"FULL{next_step:06d}.pt")
    pending = dict(step=next_step, base=cursor["full"], output=next_full["path"])
    if pending_fit:
        atomic_json(arm / "pending-update.json", pending)
    observed = []
    inference = SimpleNamespace(close=lambda: observed.append("closed"))
    monkeypatch.setattr(
        training,
        "open_training",
        lambda *a, **k: pytest.fail("completed updates replayed"),
    )
    monkeypatch.setattr(training, "open_inference", lambda *a, **k: inference)

    def compare(cases, variation, checkpoint, alpha, profile, *, owner, integrity_only):
        assert not integrity_only
        assert cases == ["rates"] and owner is inference and asdict(checkpoint) == raw
        return dict(raw=raw, status="pass", mean_gain=0.2)

    outputs = SimpleNamespace(root=tmp_path, runtime=object(), compare=compare)
    cache = SimpleNamespace(index={"identity": {"variation": "fixture"}})
    result = training.train(outputs, cache, {"rates": ["rates"]}, rates, 256, "screen")
    assert result["mean_gain"] == 0.2 and observed == ["closed"]
    assert read(arm / "screen/64.json") == result
    assert read(arm / "cursor.json") == cursor
    if pending_fit:
        assert read(arm / "pending-update.json") == pending
        recovered, needs_commit = training.recover_pending(arm, cursor, through_step=next_step)
        assert needs_commit and recovered["full"] == next_full


def test_unattended_search_measures_critic_and_bank_at_viable_generator(
    tmp_path, monkeypatch
):
    from lumen_studio.study import cli

    ref = dict(g=0.004, d=0.01, particle=0.1)
    calls = []

    def train_stub(
        outputs, cache, panels, rates, steps, phase, *, schedule_horizon=None
    ):
        assert phase == "screen"
        calls.append(tuple(rates.values()))
        if rates["g"] >= ref["g"]:
            raise cli.Catastrophe("split")
        gain = 0.3 if rates["d"] == 0.02 else 0.1
        return dict(status="pass", mean_gain=gain)

    monkeypatch.setattr(cli, "train", train_stub)
    options = cli.screened_rates(SimpleNamespace(root=tmp_path), None, None, ref, 256)
    assert next(options) == dict(g=0.002, d=0.02, particle=0.1)
    assert len(calls) == len(set(calls))
    assert len(calls) <= 31
    assert (0.002, 0.04, 0.1) in calls
    assert (0.002, 0.01, 0.05) in calls and (0.002, 0.01, 0.2) in calls


@pytest.mark.parametrize("check", ["milestone", "original-scenes"])
@pytest.mark.parametrize("unanswered", [False, True])
def test_retry_missing_panel_readings_on_the_committed_raw(tmp_path, monkeypatch, check, unanswered):
    from dataclasses import asdict
    from lumen_studio.study import training

    rates = dict(g=.001, d=.002, particle=.003)
    arm = arm_path(tmp_path, rates)
    path = tmp_path / "RAW000004.safetensors"
    path.write_bytes(b"retained RAW")
    raw = training.file_pin(path)
    atomic_json(arm / "cursor.json", dict(step=4, raw=asdict(raw), rates=rates))
    receipt = arm / ("fit/4.json" if check == "milestone" else "fit-rate-panel.json")
    integrity = dict(status="unmeasured", checks={"broken": None if unanswered else .6})
    saved = dict(raw=asdict(raw), step=4, status="unmeasured", mean_gain=.2,
                 pairs=[dict(gain=.2, on=dict(integrity=integrity))])
    atomic_json(receipt, saved)
    calls = []

    def compare(*args, **kwargs):
        calls.append(args[2])
        return dict(saved, status="fail")

    monkeypatch.setattr(training, "open_inference", lambda *a, **k: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(training, "open_training", lambda *a, **k: pytest.fail("replayed optimizer"))
    outputs = SimpleNamespace(root=tmp_path, runtime=None, compare=compare)
    cache = SimpleNamespace(index={"identity": {"variation": "demo"}})
    if check == "milestone":
        def retry():
            return training.train(outputs, cache, {"steps": []}, rates, 4, "fit")
    else:
        def retry():
            return training.recheck_screened_cases(outputs, cache, {"rates": []}, rates, 4, saved, required=True)

    if unanswered:
        with pytest.raises(training.Catastrophe):
            retry()
        assert calls == [raw]
        assert read(arm / "failure.json")["step"] == 4
        assert read(next((receipt.parent / "history").glob("*.json"))) == saved
    else:
        if check == "milestone":
            assert retry() == saved
        else:
            with pytest.raises(Unmeasured):
                retry()
        assert calls == [] and read(receipt) == saved


def test_extending_teacher_attempts_preserves_validation_membership(tmp_path):
    from dataclasses import asdict
    from particle_sliders.candidate_failure import FileRecord
    from lumen_studio.study.teachers import validation_panels

    target = tmp_path / "off.png"
    target.write_bytes(b"frozen OFF")
    off = dict(
        integrity={"status": "pass"}, output=asdict(FileRecord.from_path(target))
    )
    accepted = [
        dict(prompt="one", seed=10, off=off),
        dict(prompt="two", seed=20, off=off),
    ]
    atomic_json(tmp_path / "validation.json", {"steps": accepted})
    groups = {
        "steps": [
            dict(prompt=p, seed=s) for p, s in (("one", 10), ("two", 20), ("three", 30))
        ]
    }
    assert validation_panels(SimpleNamespace(root=tmp_path), groups, 12) == {
        "steps": accepted
    }
    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed OFF image"):
        validation_panels(SimpleNamespace(root=tmp_path), groups, 12)


def test_confirmed_raw_can_move_with_its_outcome(tmp_path):
    from dataclasses import asdict
    from lumen_studio_scoped.training import file_pin
    from lumen_studio.study.replay import locate_raw

    original = tmp_path / "RAW000064.safetensors"
    original.write_bytes(b"selected adapter")
    record = asdict(file_pin(original))
    copied = tmp_path / "export"
    copied.mkdir()
    moved = original.rename(copied / original.name)
    assert locate_raw(record, copied).path == str(moved)
    moved.write_bytes(b"different adapter")
    with pytest.raises(ValueError, match="RAW bytes"):
        locate_raw(record, copied)


@pytest.mark.parametrize(("budget", "screened"), [(3, 1), (256, 64)])
def test_late_split_on_a_previously_screened_case_stops_promotion(tmp_path, budget, screened):
    from dataclasses import asdict
    from lumen_studio_scoped.training import file_pin
    from lumen_studio.study.training import Catastrophe, recheck_screened_cases

    rates = {"g": 0.1, "d": 0.2, "particle": 0.3}
    arm = arm_path(tmp_path, rates)
    path = tmp_path / f"RAW{budget:06d}.safetensors"
    path.write_bytes(b"full-budget adapter")
    raw = asdict(file_pin(path))
    atomic_json(arm / f"screen/{screened}.json", dict(status="pass"))
    atomic_json(
        arm / "fit-rate-panel.json", dict(raw=raw, status="fail", mean_gain=0.44)
    )
    with pytest.raises(Catastrophe, match="screened case"):
        recheck_screened_cases(
            SimpleNamespace(root=tmp_path), None, None, rates, budget, dict(raw=raw)
        )
    stop = read(arm / "failure.json")
    assert stop["step"] == budget and stop["phase"] == "fit-rate-panel"


def test_stock_defaults_and_existing_run_rates(tmp_path):
    from lumen_studio.study.cli import arguments, training_plan, REFERENCE

    args = arguments(
        ["--vibe", "1990s anime", "--out", str(tmp_path), "--model-dir", "."]
    )
    config = json.loads(args.spec.read_text())["concepts"]["1990s anime"]
    plan = training_plan(args, tmp_path, "1990s anime", config)
    chosen = dict(g=0.000375, d=0.018, particle=0.03)
    assert plan == dict(rates=REFERENCE, budget=192, horizon=256)
    assert training_plan(
        args, tmp_path, "1990s anime", config | {"different": True}
    ) == dict(rates=REFERENCE, budget=256, horizon=256)
    args.search_rates = True
    assert training_plan(args, tmp_path, "1990s anime", config) == dict(
        rates=REFERENCE, budget=256, horizon=256
    )
    atomic_json(
        tmp_path / "training-config.json",
        {"rates": chosen, "horizon": 256, "max_updates": 128},
    )
    args.particle_lr = 0.02
    assert training_plan(args, tmp_path, "1990s anime", config) == dict(
        rates=chosen | {"particle": 0.02}, budget=128, horizon=256
    )
    args.steps = 64
    assert training_plan(args, tmp_path, "1990s anime", config)["budget"] == 64


def test_study_keeps_previous_runtime_state_when_reopened(tmp_path, capsys):
    from lumen_studio.study.cli import main

    old_config = tmp_path / "data-config.json"
    old_status = tmp_path / "status.json"
    old_config.write_text('{"schema":"anima-stock-empf-study-v2"}\n')
    old_status.write_text('{"status":"confirmed"}\n')
    before = old_config.read_bytes(), old_status.read_bytes()
    result = main(["--vibe", "Final Boss", "--model-dir", ".", "--out", str(tmp_path)])
    assert result == 2
    assert "original runtime" in json.loads(capsys.readouterr().out)["reason"]
    assert (old_config.read_bytes(), old_status.read_bytes()) == before


def test_default_falls_back_lazily_and_explicit_rate_remains_fixed(monkeypatch):
    from lumen_studio.study import cli

    original = dict(g=0.1, d=0.2, particle=0.3)
    second = original | {"d": 0.1}
    called = []

    def alternatives(*args):
        called.append(True)
        yield original
        yield second

    monkeypatch.setattr(cli, "screened_rates", alternatives)
    args = SimpleNamespace(
        search_rates=False, steps=256, g_lr=None, d_lr=None, particle_lr=None
    )
    plan = dict(rates=original, budget=256, horizon=256)
    it = cli.fit_candidates(None, None, None, plan, args)
    assert next(it) == original and not called
    assert list(it) == [second] and called == [True]
    args.g_lr = original["g"]
    assert list(cli.fit_candidates(None, None, None, plan, args)) == [original]
    assert called == [True]


def test_strength_regression_gate_does_not_rank_by_screen_panel_score(tmp_path):
    from lumen_studio.study.training import select_strength

    rows = [
        dict(alpha=a, mean_gain=score, status="pass")
        for a, score in [(1.0, 0.2), (0.5, 0.1), (1.5, 0.4)]
    ]
    trials = []

    def check(row):
        trials.append(row["alpha"])
        return dict(status="fail" if row["alpha"] == 1.5 else "pass", mean_gain=-0.7)

    assert select_strength(rows, tmp_path / "strengths.json", check)["alpha"] == 1
    assert trials == [1.5, 1.0]
    assert read(tmp_path / "strengths.json")[2]["status"] == "fail"


def test_shorter_execution_cap_preserves_numeric_horizon(tmp_path, monkeypatch):
    from lumen_studio.study import training

    def inspect(*args, **kwargs):
        assert kwargs["total_steps"] == 256
        raise RuntimeError("verified numerical horizon")

    monkeypatch.setattr(training, "open_training", inspect)
    outputs = SimpleNamespace(root=tmp_path, runtime=object())
    cache = SimpleNamespace(
        index={"identity": {"variation": "x"}, "fingerprint": "fixture"}
    )
    with pytest.raises(RuntimeError, match="verified numerical horizon"):
        training.train(
            outputs,
            cache,
            {},
            dict(g=0.001, d=0.01, particle=0.03),
            192,
            "fit",
            schedule_horizon=256,
        )


def test_confirmation_reserves_one_setting_across_interruptions(tmp_path, monkeypatch):
    from lumen_studio.study import cli

    rates = dict(g=0.000375, d=0.009, particle=0.03)
    strength = dict(
        raw={"path": str(tmp_path / "RAW.safetensors")}, alpha=0.5, profile="constant"
    )
    atomic_json(tmp_path / "RAW.scoped.json", {"completed_steps": 192})
    outputs = SimpleNamespace(root=tmp_path, concept="demo")

    def candidates(*args):
        yield rates
        pytest.fail("Another rate was tried after reserving the holdout")

    monkeypatch.setattr(cli, "fit_candidates", candidates)
    monkeypatch.setattr(cli, "train", lambda *a, **kw: {})
    monkeypatch.setattr(cli, "recheck_screened_cases", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "select_checkpoint", lambda *a: {"raw": strength["raw"]})
    monkeypatch.setattr(cli, "tune", lambda *a, **kw: strength)
    plan = {"budget": 192, "horizon": 256}
    selection = cli.choose_for_confirmation(outputs, None, {}, plan, None)
    assert selection == dict(rates=rates, strength=strength, selected_step=192)
    assert read(tmp_path / "confirmation-selection.json") == selection
    monkeypatch.setattr(
        cli, "fit_candidates", lambda *a: pytest.fail("Repeated the search")
    )
    assert cli.choose_for_confirmation(outputs, None, {}, plan, None) == selection


def test_preexisting_outcome_preserves_original_holdout_selection(tmp_path):
    from lumen_studio.study.cli import choose_for_confirmation

    selection = dict(
        rates={"g": 0.01, "d": 0.02, "particle": 0.03},
        selected_step=64,
        strength={"alpha": 1.0, "profile": "constant", "raw": {"sha256": "archive"}},
    )
    atomic_json(
        tmp_path / "outcome.json", dict(confirmation={"status": "fail"}, **selection)
    )
    assert (
        choose_for_confirmation(SimpleNamespace(root=tmp_path), None, {}, {}, None)
        == selection
    )
    assert read(tmp_path / "confirmation-selection.json") == selection


@pytest.mark.parametrize(
    "structural_result,expected", [("fail", "fail"), ("pass", "unmeasured")]
)
def test_missing_effect_cannot_hide_a_defect_or_rank_a_partial_panel(
    tmp_path, structural_result, expected
):
    from lumen_studio.study.outputs import Outputs
    from lumen_studio_scoped.training import file_pin

    record = tmp_path / "raw"
    record.write_bytes(b"test")
    import torch

    runtime = SimpleNamespace(
        scheduler=lambda _: SimpleNamespace(sigmas=torch.tensor([1.0, 0.0]))
    )
    outputs = SimpleNamespace(
        runtime=runtime,
        image=lambda prompt, seed, **kwargs: seed,
        score=lambda seed: {
            "judgment": {"score": 0.8 if seed else None},
            "integrity": {"status": "pass" if seed else structural_result},
        },
    )
    cases = [
        {"prompt": "adult portrait", "seed": seed, "off": {"judgment": {"score": 0.2}}}
        for seed in (0, 1)
    ]
    result = Outputs.compare(outputs, cases, "demo", file_pin(record), 1.0, "constant")
    assert result["status"] == expected and result["mean_gain"] is None
    assert result["pairs"][0]["gain"] is None and result["pairs"][1][
        "gain"
    ] == pytest.approx(0.6)


def test_intermediate_watch_only_requests_structural_readings(tmp_path, monkeypatch):
    from lumen_studio.study.objectives import WORKING_BOSS
    from lumen_studio.study.outputs import Outputs
    from lumen_studio_scoped.training import file_pin
    import torch

    path = tmp_path / "image"
    path.write_bytes(b"fixed")
    record = file_pin(path)
    runtime = SimpleNamespace(scheduler=lambda _: SimpleNamespace(sigmas=torch.tensor([1., 0.])))
    out = Outputs(tmp_path, runtime, "Final Boss", {}, objective=WORKING_BOSS)
    monkeypatch.setattr(out, "image", lambda *a, **k: record)
    monkeypatch.setattr(out, "integrity", SimpleNamespace(check=lambda r: {"status": "pass"}))
    monkeypatch.setattr(out, "score", lambda r: pytest.fail("Intermediate effect call"))
    monkeypatch.setattr(out, "with_objective", lambda r: pytest.fail("Intermediate objective call"))
    cases = [dict(prompt="a room", seed=1, off={"judgment": {"score": 0.}})]
    result = out.compare(cases, "vibe", record, 1., "constant", integrity_only=True)
    assert result["integrity_only"] and result["status"] == "pass" and result["mean_gain"] is None


def test_missing_effect_replaces_the_teacher_seed(tmp_path):
    class Missed(RenderFixture):
        def score(self, record):
            result = super().score(record)
            if record[1] == 37 or record[0] == "treatment missing":
                result["judgment"]["score"] = None
            return result

    config = {
        "neutral_ceiling": 0.35,
        "teachers": [
            {
                "neutral": "adult portrait",
                "seed": 37,
                "treatments": ["treatment missing", "treatment clear"],
            }
        ],
    }
    manifest = collect(Missed(tmp_path), config, "demo", 1, 2)
    assert manifest["rows"][0]["seeds"] == [37 + 104729]
    attempts = read(tmp_path / "teacher-decisions.json")
    assert attempts[0]["treatments"] == []
    assert attempts[1]["treatments"][0]["gain"] is None
    assert attempts[1]["treatments"][0]["eligible"] is False


def test_midrun_screen_regression_stops_before_another_update(tmp_path):
    from dataclasses import asdict
    from lumen_studio.study.training import score_rate_panel, Catastrophe
    from lumen_studio_scoped.training import file_pin

    adapter = tmp_path / "RAW000128.safetensors"
    adapter.write_bytes(b"matched split at 128")
    raw = file_pin(adapter)
    receipt = tmp_path / "fit-screen/128.json"
    failed = {"status": "fail", "raw": asdict(raw), "mean_gain": 0.47}
    with pytest.raises(Catastrophe, match="update 128"):
        score_rate_panel(tmp_path, receipt, 128, raw, lambda: failed)
    assert read(receipt) == failed
    assert read(tmp_path / "failure.json")["step"] == 128


def test_uncertain_original_scene_excludes_that_quarter(tmp_path):
    rates = {"g": 0.1, "d": 0.2, "particle": 0.3}
    arm = arm_path(tmp_path, rates)
    for step, gain in zip((64, 128, 192, 256), (0.1, 0.8, 0.4, 0.3)):
        atomic_json(
            arm / "fit" / f"{step}.json",
            {"step": step, "status": "pass", "mean_gain": gain},
        )
    atomic_json(arm / "fit-screen/128.json", {"status": "unmeasured"})
    assert select_checkpoint(tmp_path, rates, 256)["step"] == 256


def test_known_split_stays_in_fresh_final_boss_runs_and_prior_panels_are_frozen(
    tmp_path,
):
    from lumen_studio.study.cli import arguments, study_panels
    from lumen_studio.contracts import digest

    spec = read(
        arguments(["--vibe", "Final Boss", "--out", ".", "--model-dir", "."]).spec
    )
    (extra,) = spec["screen_cases"]["Final Boss"]
    assert extra["seed"] == 553304 and "older man" in extra["prompt"]
    panels, required = study_panels(spec, "Final Boss", tmp_path)
    assert required and panels["rates"] == [*spec["validation"]["rates"], extra]
    assert (
        panels["steps"] == spec["validation"]["steps"]
        and panels["confirm"] == spec["confirmation_cases"]["Final Boss"]
    )
    assert study_panels(spec, "1990s anime", tmp_path) == (spec["validation"], False)
    atomic_json(
        tmp_path / "data-config.json",
        {
            "spec": digest(
                dict(
                    teachers=spec["concepts"]["Final Boss"],
                    validation=spec["validation"],
                )
            )
        },
    )
    assert study_panels(spec, "Final Boss", tmp_path) == (spec["validation"], False)


def test_selection_only_keeps_heldout_unconsumed_and_preserves_existing_status(
    tmp_path, monkeypatch
):
    from lumen_studio.study import cli

    summary = {"status": "selected", "raw": {"sha256": "fixture"}, "steps": 32}
    args = [
        "--vibe",
        "Final Boss",
        "--model-dir",
        ".",
        "--out",
        str(tmp_path),
        "--select-only",
    ]
    monkeypatch.setattr(
        cli,
        "run",
        lambda options: (
            summary if options.select_only else pytest.fail("Unexpected phase")
        ),
    )
    assert cli.main(args) == 0
    assert read(tmp_path / "selection-summary.json") == summary
    assert read(tmp_path / "status.json") == summary
    assert not (tmp_path / "outcome.json").exists()
    atomic_json(tmp_path / "outcome.json", {"confirmed": True})
    atomic_json(tmp_path / "status.json", {"status": "confirmed"})
    assert (
        cli.main(args) == 0 and read(tmp_path / "status.json")["status"] == "confirmed"
    )


def test_bundled_recipes_bind_the_confirmed_budgets_and_holdouts(tmp_path):
    from particlegan import get_recipe
    from lumen_studio.study.cli import arguments, study_panels, training_plan

    recipe = get_recipe('unified_v17')
    stock = dict(g=recipe.lr, d=recipe.lr * recipe.d_lr_mult, particle=recipe.lr * recipe.prior_lr_mult)
    for title, budget in (
        ("Final Boss", 192),
        ("1990s anime", 192),
        ("Visually appealing character", 256),
    ):
        args = arguments(["--vibe", title, "--out", str(tmp_path), "--model-dir", "."])
        spec = read(args.spec)
        measured = read(args.spec.with_name("study-recipes.json"))["concepts"][title]
        plan = training_plan(args, tmp_path, title, spec["concepts"][title])
        start = measured.get("fresh_training", measured)
        assert plan == {"rates": stock, "budget": budget, "horizon": start.get("horizon", 256)}
        if title == "Final Boss":
            old = tmp_path / "failed"
            atomic_json(old / "training-config.json", dict(rates=measured["rates"], max_updates=128, horizon=256))
            assert training_plan(args, old, title, spec["concepts"][title]) == dict(
                rates=measured["rates"], budget=128, horizon=256
            )
        groups, _ = study_panels(spec, title, tmp_path)
        assert [case["seed"] for case in groups["confirm"]] == measured[
            "held_out_seeds"
        ]
        assert (
            len(measured["per_case_gains"]) == 4 and min(measured["per_case_gains"]) > 0
        )
        assert all(
            re.search(r"\badult\b|\b\d+-year-old\b", case["prompt"], re.IGNORECASE)
            for case in groups["confirm"]
        )


@pytest.mark.parametrize("concept", ["Final Boss", "1990s anime", "Visually appealing character"])
def test_teacher_requires_its_concept_pair_check(tmp_path, concept):
    from lumen_studio.contracts import digest
    from lumen_studio.vibe import validate_manifest
    outputs = RenderFixture(tmp_path)

    def paired(neutral, positive):
        return dict(
            status="fail" if len(outputs.calls) == 2 else "pass",
            **({"separate_boss": 0.95 if len(outputs.calls) == 2 else 0.03}
               if concept == "Final Boss" else {"paired_effect": 0.1 if len(outputs.calls) == 2 else 0.95}),
            neutral=neutral["output"]["sha256"],
            positive=positive["output"]["sha256"],
        )

    outputs.teacher_pair = paired
    cfg = dict(
        neutral_ceiling=0.35,
        teachers=[dict(neutral="original", treatments=["treatment"], seed=11)],
    )
    result = collect(outputs, cfg, concept, 1, 2)
    assert result["rows"][0]["seeds"] == [104740]
    tried = read(tmp_path / "teacher-decisions.json")
    assert tried[0]["treatments"][0]["pair_check"]["status"] == "fail"
    assert not tried[0]["treatments"][0]["eligible"]
    assert result["rows"][0]["selection"]["pair_check"]["status"] == "pass"
    result["rows"][0]["selection"]["pair_check"]["neutral"] = "other image"
    result["sha256"] = digest({k: v for k, v in result.items() if k != "sha256"})
    with pytest.raises(ValueError, match="paired check"):
        validate_manifest(result)


def test_alpha_search_finds_intact_interior_and_checks_rising_edge(tmp_path):
    from particle_sliders.candidate_failure import FileRecord
    from lumen_studio.study.training import refine_strength

    path = tmp_path / "raw"
    path.write_bytes(b"saved weights")
    raw = FileRecord.from_path(path)
    case = dict(prompt="portrait", seed=3, off={"judgment": {"score": 0.0}})

    def run(center, ceiling):
        tried = {}

        def evaluate(alpha):
            gain = 1 / (1 + abs(center - alpha))
            status = "pass" if alpha <= ceiling else "unmeasured"
            tried[alpha] = dict(
                alpha=alpha,
                status=status,
                mean_gain=gain,
                pairs=[dict(case=case, on={"judgment": {"score": gain}})],
            )
            return tried[alpha]

        refine_strength(raw, [case], evaluate, strongest=5.0)
        return tried

    observations = run(1.1875, 1.3)
    assert (
        max(
            (a for a in observations if a <= 1.3),
            key=lambda a: observations[a]["mean_gain"],
        )
        == 1.1875
    )
    assert 5.0 in run(5.0, 5.0)
    assert 0.125 in run(0.125, 0.25)


def test_boss_effect_comparison_requires_exact_offs_cases_and_rubric():
    from lumen_studio.study.cli import arguments
    from lumen_studio.study.reference import compare_boss_reference

    spec_file = arguments(
        ["--vibe", "Final Boss", "--out", ".", "--model-dir", "."]
    ).spec
    spec = read(spec_file)
    rubric = spec["concepts"]["Final Boss"]["effect"]
    ref = read(spec_file.with_name("final-boss-reference.json"))
    cases = spec["confirmation_cases"]["Final Boss"]
    rows = [
        dict(
            case=dict(
                prompt=c["prompt"],
                seed=r["seed"],
                off=dict(
                    output=dict(sha256=r["off_sha256"]),
                    judgment=dict(score=r["off_score"]),
                ),
            ),
            on=dict(output=dict(sha256="abc"), integrity=dict(status="pass")),
            gain=0.1,
        )
        for c, r in zip(cases, ref["cases"], strict=True)
    ]
    comparison = compare_boss_reference(dict(pairs=rows[::-1]), rubric)
    assert comparison["status"] == "matched" and comparison["difference"] < -0.8
    assert compare_boss_reference(dict(pairs=rows), {})["status"] == "unmatched"
    rows[0]["case"]["off"]["output"]["sha256"] = "changed"
    assert compare_boss_reference(dict(pairs=rows), rubric)["status"] == "unmatched"


def test_pinned_boss_targets_use_actual_neutral_and_only_late_cues(tmp_path):
    import torch
    from PIL import Image
    from lumen_studio.contracts import file_hash
    from lumen_studio.study.boss_targets import field_context, target_field

    mask = tmp_path / "matte.png"
    Image.new("L", (2, 2), 255).save(mask)
    recipe = dict(
        rows={
            "target": dict(
                neutral_sha256="source",
                matte=mask.name,
                matte_sha256=file_hash(mask),
                explicit="strong cue",
            )
        }
    )
    row = dict(
        selection={
            side: {"output": {"sha256": sha}}
            for side, sha in [("neutral", "source"), ("positive", "target")]
        }
    )
    calls = []

    def predict(latent, step, text):
        calls.append((step, text))
        return torch.tensor([[[[[0.0, 1.0], [0.0, 1.0]]]]])

    rt = SimpleNamespace(device="cpu", encode=lambda prompt: prompt, predict=predict)
    ctx = field_context(rt, recipe, tmp_path, row, (2, 2))
    neutral = torch.zeros((1, 1, 1, 2, 2))
    positive = torch.tensor([[[[[1.0, 0.0], [1.0, 0.0]]]]])
    record = dict(latent=neutral, timestep=5.0, position=6)
    assert torch.equal(target_field(rt, record, neutral, positive, ctx), positive)
    adjusted = target_field(rt, dict(record, position=7), neutral, positive, ctx)
    assert calls == [(5.0, "strong cue")] and not torch.equal(adjusted, positive)
    assert torch.isclose(adjusted.norm(), positive.norm())
    row["selection"]["neutral"]["output"]["sha256"] = "changed"
    with pytest.raises(ValueError, match="selected image pair"):
        field_context(rt, recipe, tmp_path, row, (2, 2))


def test_builtin_boss_recipe_is_available_to_installed_cli():
    from lumen_studio.study.cli import arguments
    from lumen_studio.contracts import file_hash

    args = arguments(
        [
            "--vibe",
            "Final Boss",
            "--out",
            ".",
            "--model-dir",
            ".",
            "--boss-targets",
            "late-cues",
        ]
    )
    recipe = read(args.boss_targets)
    assert recipe["method"] == "late-cues-v1" and len(recipe["rows"]) == 8
    for entry in recipe["rows"].values():
        assert (
            file_hash(args.boss_targets.parent / entry["matte"])
            == entry["matte_sha256"]
        )


@pytest.mark.parametrize("concept", ["Final Boss", "1990s anime", "Visually appealing character"])
def test_publish_command_keeps_completed_trial_below_reference(tmp_path, monkeypatch, concept):
    from lumen_studio.study import cli

    args = ["--vibe", concept, "--out", str(tmp_path), "--model-dir", "."]
    outcome = dict(
        vibe=concept,
        strength={"raw": {"sha256": "a"}},
        selected_step=128,
        confirmation={"mean_gain": 0.1},
    )
    atomic_json(tmp_path / "outcome.json", outcome)
    monkeypatch.setattr(cli, "run", lambda _: outcome)
    for decision, code in [
        ("retain_reference", 3),
        ("reference_unmeasured", 3),
        ("exceeds_reference", 0),
    ]:
        atomic_json(tmp_path / "reference-comparison.json", {"decision": decision})
        assert cli.main(args) == code
        assert cli.main([*args, "--require-reference-gain"]) == code
        assert cli.main([*args, "--no-require-reference-gain"]) == 0
        assert read(tmp_path / "status.json")["release_decision"] == decision
        assert read(tmp_path / "outcome.json") == outcome


@pytest.mark.parametrize(
    "http_status,succeeds", [(502, True), (400, False), (None, False)]
)
def test_transient_judge_keeps_first_receipt_and_never_repeats_unknown_transport(
    tmp_path, monkeypatch, http_status, succeeds
):
    from io import BytesIO
    from urllib.error import HTTPError
    from particle_sliders import alpha_tune_jev as api
    from particle_sliders.candidate_failure import FileRecord
    from lumen_studio.study import judge

    png = tmp_path / "image.png"
    png.write_bytes(bytes.fromhex("89504e470d0a1a0a") + b"fixture")
    img = api._Image.read(FileRecord.from_path(png))
    questions = {"check": {"type": "noul", "instructions": "Check"}}
    calls = []

    def request(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            if http_status is None:
                raise OSError("response lost")
            raise HTTPError(api.JEV_URL, http_status, "test status", {}, BytesIO())
        return BytesIO(
            json.dumps({"answers": {"check": {"type": "noul", "noul": 0.1}}}).encode()
        )

    monkeypatch.setattr(api, "urlopen", request)
    monkeypatch.setenv("NANOGPT_API_KEY", "fixture")
    monkeypatch.setattr(judge.time, "sleep", lambda _: None)
    receipts = tmp_path / "receipts"
    scorer = judge.StudyJudge(receipts, "fixture")
    for _ in range(2):
        decision = scorer._decide((img,), "state", questions)
        assert decision == ({"check": 0.1} if succeeds else None)
    assert len(calls) == (2 if succeeds else 1)
    if http_status is not None:
        (first,) = receipts.glob("*.json")
        assert read(first)["response"] == {"http_status": http_status}
    else:
        assert list(receipts.glob("*.pending"))


def test_failed_alpha_search_cannot_change_the_training_decision(tmp_path, monkeypatch):
    from lumen_studio.study import cli

    path = tmp_path / "saved.safetensors"
    atomic_json(path.with_suffix(".scoped.json"), {"completed_steps": 448})
    frozen = {"raw": {"path": str(path), "sha256": "fixed"}, "rates": {"g": 1}, "screened": False}
    atomic_json(tmp_path / "training-selection.json", frozen)
    monkeypatch.setattr(cli, "fit_candidates", lambda *a: pytest.fail("Re-entered training selection"))
    def failed(outputs, cache, panels, selected, *, screened):
        assert selected == frozen and not screened
        raise Unmeasured("No measured usable strength")
    monkeypatch.setattr(cli, "tune", failed)
    with pytest.raises(Unmeasured, match="usable strength"):
        cli.choose_for_confirmation(SimpleNamespace(root=tmp_path), None, {}, {"budget": 448}, None)
    with pytest.raises(ValueError, match="final training budget"):
        cli.choose_for_confirmation(SimpleNamespace(root=tmp_path), None, {}, {"budget": 512}, None)
    assert read(tmp_path / "training-selection.json") == frozen
    assert not (tmp_path / "confirmation-selection.json").exists()


def test_constant_calibration_varies_only_alpha_on_the_frozen_raw(tmp_path):
    from dataclasses import asdict
    from particle_sliders.candidate_failure import FileRecord
    from lumen_studio.study.training import calibrate_constant

    path = tmp_path / "RAW"
    path.write_bytes(b"one training selection")
    raw = FileRecord.from_path(path)
    case = dict(prompt="portrait", seed=3, off={"judgment": {"score": 0.0}})
    probes = []

    def compare(cases, variation, checkpoint, alpha, profile, *, owner):
        assert checkpoint == raw and profile == "constant" and variation == "vibe"
        assert cases == [case]
        gain = 1 / (1 + abs(1.1875 - alpha))
        probes.append(alpha)
        return dict(raw=asdict(raw), alpha=alpha, profile=profile, gains=[alpha] * 10,
                    mean_gain=gain, status="pass",
                    pairs=[dict(case=case, on={"judgment": {"score": gain}})])

    outputs = SimpleNamespace(root=tmp_path, compare=compare)
    panels = {"steps": [case]}
    selected = calibrate_constant(outputs, panels, "vibe", raw)
    assert selected["alpha"] == pytest.approx(1.1875, abs=1/32)
    assert len(probes) == len(set(probes)) > 5
    assert all(row["gains"] == [row["alpha"]] * 10 for row in read(tmp_path / "strengths.json"))


def test_gallery_displays_fixed_training_probes_before_scalar_calibration(tmp_path):
    from lumen_studio.study.leaderboard import gallery

    raw = {"path": str(tmp_path / "RAW.safetensors"), "sha256": "chosen"}
    picture = {"path": str(tmp_path / "image.png")}
    pair = dict(case={"seed": 3, "off": {"output": picture}}, on={"output": picture}, gain=0.2)
    trial = dict(raw=raw, profile="constant", alpha=1.25, gains=[1.25] * 10,
                 pairs=[pair], status="pass", mean_gain=0.2)
    rates = dict(g=0.001, d=0.01, particle=0.02)
    arm = tmp_path / "rates" / "arm"
    atomic_json(arm / "cursor.json", dict(rates=rates))
    atomic_json(arm / "fit/64.json", dict(trial, alpha=1.0, gains=[1.0] * 10))
    atomic_json(tmp_path / "training-selection.json", dict(raw=raw, rates=rates))
    atomic_json(tmp_path / "strengths.json", [trial])
    gallery(tmp_path, dict(vibe="test", strength=trial, selected_step=64, confirmation=trial))
    page = (tmp_path / "leaderboard.md").read_text()
    assert page.index("## Training progress") < page.index("## Constant alpha calibration")
    assert "[64](rates/arm/fit/64.json) · selected" in page
    assert "1.25" in page


def test_lr_search_follows_rising_critic_and_particle_edges_at_fixed_g(tmp_path, monkeypatch):
    from math import log2
    from types import SimpleNamespace
    from lumen_studio.study import cli

    ref = dict(g=.001, d=.01, particle=.03)
    def train(outputs, cache, panels, rates, steps, phase, *, schedule_horizon):
        assert phase == "screen" and steps == 64 and schedule_horizon == 512
        score = 1 - sum(abs(log2(rates[role] / target)) for role, target in (("g", .001), ("d", .04), ("particle", .06))) / 10
        return dict(status="pass", mean_gain=score)
    monkeypatch.setattr(cli,"train",train)
    gen=cli.screened_rates(SimpleNamespace(root=tmp_path), None, None, ref, 64, 512)
    assert next(gen) == dict(g=.001, d=.04, particle=.06)
    result=read(tmp_path/"rate-search-coverage.json")
    assert result["screen_updates"] == 16 and result["alpha"] == 1.0
    assert result["status"] == "neighborhood-tested" and not result["untested"]
    attempts=read(tmp_path/"rate-search.json")
    assert len(attempts) == len({tuple(r["rates"].values()) for r in attempts})


@pytest.mark.parametrize(("budget", "screen_updates"), [(3, 1), (64, 16)])
def test_lr_search_reports_untested_edge_at_the_arm_budget(tmp_path, monkeypatch, budget, screen_updates):
    from types import SimpleNamespace
    from lumen_studio.study import cli
    reference = dict(g=.001,d=.01,particle=.03)
    def screen(outputs, cache, panels, rates, *args, **kwargs):
        return dict(status="pass", mean_gain=rates["d"])
    monkeypatch.setattr(cli,"train",screen)
    assert next(cli.screened_rates(SimpleNamespace(root=tmp_path),None,None,reference,budget,arm_budget=7))["d"]==.02
    coverage=read(tmp_path/"rate-search-coverage.json")
    assert coverage["screen_updates"] == screen_updates
    assert coverage["status"]=="arm-budget" and dict(reference,d=.04) in coverage["untested"]


def test_interrupted_transaction_resumes_only_from_verified_checkpoints(tmp_path):
    from dataclasses import asdict
    from lumen_studio.study.training import recover_pending
    from lumen_studio_scoped.training import file_pin

    attempt = tmp_path / "attempts" / "first"
    attempt.mkdir(parents=True)
    base = attempt / "FULL000103.pt"
    base.write_bytes(b"committed optimizer state")
    rates = dict(g=0.1, d=0.2, particle=0.3)
    previous = dict(step=103, full=asdict(file_pin(base)), rates=rates)
    output = attempt / "FULL000104.pt"
    pending = dict(step=104, base=previous["full"], output=str(output))
    intent = tmp_path / "pending-update.json"
    receipt = tmp_path / "updates/000104.json"

    atomic_json(intent, pending)
    assert recover_pending(tmp_path, previous) == (previous, False)
    assert not intent.exists()
    archived = read(attempt / "interrupted-000104.json")
    assert archived["intent"] == pending and archived["in_memory_completion"] == "unknown"

    atomic_json(intent, pending)
    output.write_bytes(b"atomically published next optimizer state")
    row = dict(step=104, full=asdict(file_pin(output)), rates=rates)
    assert recover_pending(tmp_path, previous) == (row, True)
    atomic_json(receipt, row | {"metrics": {"step": 104}})
    assert recover_pending(tmp_path, previous) == (read(receipt), True)
    output.unlink()
    with pytest.raises(RuntimeError, match="FULL is missing"):
        recover_pending(tmp_path, previous)
    assert intent.is_file()
    receipt.unlink()
    base.write_bytes(b"wrong base")
    with pytest.raises(ValueError, match="before recovery"):
        recover_pending(tmp_path, previous)


@pytest.mark.parametrize("receipt", ["training-selection.json", "confirmation-selection.json", "outcome.json"])
def test_stop_decision_precedes_calibration_and_reserved_confirmation(tmp_path, receipt):
    from lumen_studio.study import cli

    rates = dict(g=.001, d=.002, particle=.03)
    arm = arm_path(tmp_path, rates)
    atomic_json(arm / "fit/64.json", dict(status="pass", mean_gain=.8))
    atomic_json(arm / "failure.json", dict(step=48))
    atomic_json(tmp_path / receipt, dict(rates=rates, selected_step=64))
    with pytest.raises(cli.Catastrophe, match="failure.json"):
        select_checkpoint(tmp_path, rates, 64)
    with pytest.raises(cli.Catastrophe, match="failure.json"):
        cli.choose_for_confirmation(SimpleNamespace(root=tmp_path), None, {}, {"budget": 64}, None)


@pytest.mark.parametrize("objective,initial", [
    ("matched_intended_effect", dict(status="unmeasured", mean_gain=None)),
    ("working_boss_score", dict(status="pass", objective="working_boss_score", objective_score=None)),
])
@pytest.mark.parametrize("final_status,final_score", [("pass", .5), ("pass", -.1), ("fail", None)])
def test_confirmation_resumes_unanswered_panel_and_reuses_its_decision(
        tmp_path, monkeypatch, objective, initial, final_status, final_score):
    from dataclasses import asdict
    from lumen_studio.study import cli
    from lumen_studio_scoped.training import file_pin

    path = tmp_path / "RAW.safetensors"
    path.write_bytes(b"selected fixture")
    raw = asdict(file_pin(path))
    strength = dict(raw=raw, alpha=.5, profile="constant", sigmas=[1, 0], gains=[.5])
    selection = dict(strength=strength, selected_step=64, rates=dict(g=.001, d=.002, particle=.03))
    cases = [dict(prompt="held-out shore", seed=7), dict(prompt="held-out forest", seed=9)]
    panels = dict(confirm=cases)
    pairs = [dict(case=case, on=dict(integrity=dict(status="unmeasured")), gain=None) for case in cases]
    saved = dict(confirmation=dict(strength, pairs=pairs, **initial), **selection)
    atomic_json(tmp_path / "outcome.json", saved)
    outputs = SimpleNamespace(root=tmp_path, objective=objective)
    pairs = [dict(case=case, on=dict(integrity=dict(status=final_status)), gain=final_score) for case in cases]
    final = dict(strength, pairs=pairs, status=final_status, mean_gain=final_score,
                 objective=objective, objective_score=final_score)
    calls = []
    def measure(outputs_, cache, panels, chosen):
        assert chosen == strength
        calls.append(chosen)
        return final
    monkeypatch.setattr(cli, "confirm", measure)
    for _ in range(2):
        assert cli.confirm_reserved(outputs, None, panels, selection) == dict(saved, confirmation=final)
    history, = (tmp_path / "confirmation-history").glob("*.json")
    assert read(history) == saved
    assert calls == [strength]
    # The trainer and renderer must agree which setting passed, including on a cache hit.
    atomic_json(tmp_path / "outcome.json", dict(saved, confirmation=dict(final, alpha=2)))
    with pytest.raises(ValueError, match="confirmation differs"):
        cli.confirm_reserved(outputs, None, panels, selection)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("mismatch", ["calibration", "order", "off", "missing"])
def test_confirmation_requires_the_frozen_holdout(cached, mismatch, tmp_path, monkeypatch):
    from dataclasses import asdict
    from lumen_studio.study import cli
    from lumen_studio_scoped.training import file_pin

    cases = [dict(prompt="beach", seed=7, off={"hash": "a"}), dict(prompt="forest", seed=9, off={"hash": "b"})]
    wrong = {
        "calibration": [dict(cases[0], prompt="alpha search"), cases[1]],
        "order": cases[::-1],
        "off": [dict(cases[0], off={"hash": "different"}), cases[1]],
        "missing": cases[:1],
    }[mismatch]
    path = tmp_path / "weights"
    path.write_bytes(b"fixture")
    setting = dict(raw=asdict(file_pin(path)), alpha=1., profile="constant", gains=[1.], sigmas=[1., 0.])
    selection = dict(strength=setting, selected_step=64)
    panel = dict(setting, pairs=[dict(case=case) for case in wrong], status="pass", mean_gain=.9)
    outcome = tmp_path / "outcome.json"
    if cached:
        atomic_json(outcome, dict(selection, confirmation=panel))
    monkeypatch.setattr(cli, "confirm", lambda *_: panel)
    with pytest.raises(ValueError, match="frozen confirmation cases"):
        cli.confirm_reserved(SimpleNamespace(root=tmp_path), None, {"confirm": cases}, selection)
    assert outcome.exists() == cached

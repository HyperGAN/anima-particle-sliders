"""Local deterministic scene panels. No renderer, provider or model is needed."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from lumen_studio.model_profiles import TURBO
from lumen_studio.study.outputs import Unmeasured, read


@pytest.fixture
def regime(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "research/vibe-regime"))
    for key in ("GRID", "MAXIMUM", "MINIMUM_WORKING", "SEARCH", "HILLCLIMB",
                "MINIMUM_EFFECT", "MINIMUM_CLEAR", "TOLERANCE"):
        monkeypatch.delenv("ANIMA_REGIME_ALPHA_" + key, raising=False)
    monkeypatch.delenv("ANIMA_REGIME_MEASURE", raising=False)
    import regime
    return regime


RAW = {"sha256": "weights"}
CASES = {name: dict(off=name, baseline={}) for name in ("a", "b")}
GRID = [.25, .5, .75, 1.]


def row(boss, *, before=.1, quality=1., base="pass", state="pass"):
    return dict(on=boss, original=before, boss=boss, quality=quality,
                baseline_structure=base, candidate_structure=state,
                case=quality if state == base == "pass" and boss > before else 0.)


def test_one_scene_panel_per_strength_for_light_natural_and_stock(regime, tmp_path):
    # Use Studio's actual working-count and status logic, with deterministic photo readings.
    reader = regime.SceneReader(None, {"effect": "soft"})
    rows = {.25: [row(.55), row(.1)], .5: [row(.6), row(.65)],
            .75: [row(.95, quality=.5), row(.95, quality=.5)], 1.: [row(.85), row(.8)],
            2.: [row(1.), row(1.)]}
    reader.measure = lambda off, on, baseline: rows[on][off == "b"]
    renders = []

    def render(cases, alpha):
        renders.append(alpha)
        return dict.fromkeys(cases, alpha)

    with ThreadPoolExecutor(2) as pool:
        def pick(grid, cap, working):
            return regime.search(tmp_path, render, pool, reader, 7, RAW, CASES,
                                 grid=grid, maximum=cap, minimum_working=working)

        assert pick([2.], 2., None)["alpha"] == 2.
        light = pick([.75, .25, .5, .5], .75, 1)
        natural = pick(iter(GRID), 1., 2)
        stock = pick(GRID, 1., None)
        assert renders == [2., *GRID]
        assert [light["alpha"], natural["alpha"], stock["alpha"]] == [.25, .5, 1.]
        assert light["measurement_binding"] == natural["measurement_binding"] == stock["measurement_binding"]
        assert natural["trials"][0] == (.25, None)
        assert natural["reasons"][0] == (.25, "below_minimum_working")
        assert dict(natural["working_counts"]) == {.25: 1, .5: 2, .75: 2, 1.: 2}
        assert dict(natural["raw_trials"])[.25] == pytest.approx(.225)
        assert dict(natural["raw_trials"])[.75] == pytest.approx(.425)
        assert natural["search"] == pytest.approx(.525)
        assert len(list((tmp_path / "search").glob("*/selection-*.json"))) == 4
        assert pick([1., .25], 1., 2)["alpha"] == 1.  # Even in-range stale probes stay out.
        assert renders == [2., *GRID]
        reader.questions = {"effect": "new"}
        assert pick([.25], .25, 1)["measurement_binding"] != light["measurement_binding"]
        assert renders[-1] == .25


def test_target_abstains_and_retries_only_missing_reading(regime, tmp_path):
    documents = {.125: row(.9, state="fail"), .25: row(.8, state="ambiguous"),
                 .375: row(.8, base="ambiguous"), .5: row(.1), .625: row(.05), .75: row(.7)}
    calls = []

    def panel(pool, cases, alpha):
        calls.append(alpha)
        if alpha == .75 and calls.count(alpha) == 1:
            raise RuntimeError("outage")
        return dict(working=1, status="pass", rows={"a": documents[alpha]})

    def pick():
        return regime.search(tmp_path, lambda _, a: a, None, SimpleNamespace(panel=panel),
                             7, RAW, {"a": {}}, grid=list(documents), maximum=.75, minimum_working=1)

    result = pick()
    assert result["alpha"] is result["search"] is None
    assert all(score is None for a, score in result["trials"])
    assert result["damaged_strengths"] == [.125]
    assert dict(result["reasons"]) == {.125: "damaged", .25: "ambiguous_structure",
                                       .375: "baseline_structure", .5: "nonpositive_gain",
                                       .625: "nonpositive_gain", .75: "unmeasured"}
    assert pick()["alpha"] == .75
    assert calls == [*documents, .75]


def test_adaptive_target_replays_in_measured_order_below_the_cap(regime, tmp_path):
    calls = []

    def panel(pool, cases, alpha):
        calls.append(alpha)
        return dict(working=1, status="pass", rows={"a": row(.9 if alpha >= .25 else .1)})

    result = regime.search(tmp_path, lambda _, a: a, None, SimpleNamespace(panel=panel),
                           7, RAW, {"a": {}}, maximum=.625, minimum_working=1)
    assert calls == [a for a, _ in result["trials"]]
    assert max(calls) == calls[0] == .625
    assert result["alpha"] == min(a for a in calls if a >= .25)


@pytest.mark.parametrize("settings", [dict(grid=[.5, 1.], maximum=.75), dict(grid=[]),
                                      dict(grid=[0]), dict(maximum=float("nan")), dict(grid=[.5], unit=0),
                                      dict(minimum_working=0), dict(minimum_working=True), dict(minimum_working=3)])
def test_invalid_settings_fail_before_render(regime, tmp_path, settings):
    with pytest.raises(ValueError):
        regime.search(tmp_path, lambda *a: pytest.fail("render"), None, None, 7, RAW, CASES, **settings)


def test_trainer_policy_reserves_native_gain_and_prevents_unsearched_fallback(regime, tmp_path, monkeypatch):
    assert regime.strength_settings(tmp_path) == {}
    monkeypatch.setenv("ANIMA_REGIME_ALPHA_GRID", ".5,.25")
    monkeypatch.setenv("ANIMA_REGIME_ALPHA_MAXIMUM", ".5")
    monkeypatch.setenv("ANIMA_REGIME_ALPHA_MINIMUM_WORKING", "2")
    options = regime.strength_settings(tmp_path)
    spec = dict(vibe="fixture", search=[], confirmation=[], ranking=[])
    reader = SimpleNamespace(panel=lambda *a: dict(working=1, status="pass", rows=dict.fromkeys(CASES, row(.9))))
    monkeypatch.setattr(regime, "search_cases_for_run", lambda *a: CASES)
    monkeypatch.setattr(regime, "loaded", lambda *a: nullcontext(lambda cases, alpha: alpha))
    monkeypatch.setattr(regime, "verify_panel", lambda *a: dict(status="pass"))
    monkeypatch.setattr(regime, "export_slider", lambda *a: a[-1])
    monkeypatch.setattr(regime, "export_fixed", lambda *a, **k: pytest.fail("unsafe fallback"))

    def export(previous=None):
        return regime.export_searched(tmp_path, SimpleNamespace(runtime=None), spec, dict(raw=RAW),
                                      7, {}, TURBO, 16, None, reader, unit=.5, previous_export=previous, **options)

    with pytest.raises(Unmeasured, match="No measured strength"):
        export()
    reader.questions = {"effect": "new"}
    reader.panel = lambda *a: dict(working=2, status="pass", rows=dict.fromkeys(CASES, row(.9)))
    result = export()
    assert result["alpha"] == .125 and result["qualification"]["status"] == "passed"
    assert result["policy"] == read(tmp_path / "alpha-search-policy.json")
    reader.panel = lambda *a: pytest.fail("reopened reserved gain")
    assert export(result)["alpha"] == .125
    with pytest.raises(ValueError, match="different search policy"):
        export(dict(result, policy=None))
    monkeypatch.setenv("ANIMA_REGIME_ALPHA_MINIMUM_WORKING", "1")
    with pytest.raises(ValueError, match="policy changed"):
        regime.strength_settings(tmp_path)


PANEL = {name: dict(off=name, baseline={}) for name in "abcd"}


def observed(boss=.75, *, matched=.9, **fields):
    return dict(row(boss, **fields), matched=matched)


def test_hillclimb_distinguishes_clear_from_working_and_saturates(regime, tmp_path):
    # .8 with poor drawing quality still reads clearly. A well-drawn .7 does not.
    rows = {1.: [observed(), observed(.8, quality=.4), observed(.75, quality=.4), observed(.7)],
            1.25: [observed(), observed(.75, quality=.5), observed(1., quality=.4), observed(.7)],
            1.5: [observed(1.), observed(1., quality=.5), observed(1., quality=.4), observed(.7)],
            2.: [observed(1.), observed(1.), observed(1., matched=.49), observed(.74)]}
    calls = []
    def panel(pool, cases, alpha):
        calls.append(alpha)
        # Deliberately report the ordinary four working scenes. Only clear ones count here.
        return dict(working=4, status="pass", rows=dict(zip(cases, rows[alpha])))
    reader = SimpleNamespace(panel=panel, out=SimpleNamespace(drawing=regime.DrawingReader(tmp_path)))
    def pick():
        return regime.search(tmp_path, lambda _, a: a, None, reader, 7, RAW, PANEL,
                             grid=list(rows), minimum_effect=.75, minimum_clear=3, minimum_working=2)
    result = pick()
    assert result["alpha"] == 1.25
    assert result["clear"] == 3 and result["working"] == 2
    assert dict(result["clear_counts"]) == {1.: 3, 1.25: 3, 1.5: 3, 2.: 2}
    assert dict(result["working_counts"]) == {1.: 1, 1.25: 2, 1.5: 2, 2.: 2}
    assert dict(result["reasons"])[1.] == "below_minimum_working"
    assert dict(result["reasons"])[2.] == "below_minimum_clear"
    assert dict(result["trials"])[1.] == pytest.approx(-3 + .75 + (1 + .4 + .4 + .6/.65) / 4 / 1.08)
    assert result["search"] == pytest.approx((1 + .5 + .4 + .6/.65) / 4 / 1.1)
    assert dict(result["raw_trials"])[1.5] > dict(result["raw_trials"])[1.25]
    assert pick() == result and calls == list(rows)
    reader.out.drawing = regime.DrawingReader(tmp_path, intended_effect="Stained glass")
    assert pick()["measurement_binding"] != result["measurement_binding"]
    assert calls == list(rows) * 2


def test_hillclimb_discovers_late_effect_and_replays_native_confirmation(regime, tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMA_REGIME_ALPHA_HILLCLIMB", "1")
    options = regime.strength_settings(tmp_path)
    assert options == dict(hillclimb=True, minimum_effect=.75, minimum_clear=3, minimum_working=2,
                           maximum=3., tolerance=1/128, grid=None)
    calls = []
    def panel(pool, cases, alpha):
        calls.append(alpha)
        return dict(working=4, status="pass", rows={k: observed(.8 if alpha >= .8125 else .7) for k in cases})
    reader = SimpleNamespace(panel=panel, questions={"effect": "fixture"})
    spec = dict(vibe="Stained glass", search=[{"id": name} for name in PANEL], confirmation=[], ranking=[])
    monkeypatch.setattr(regime, "search_cases_for_run", lambda *a: PANEL)
    monkeypatch.setattr(regime, "loaded", lambda *a: nullcontext(lambda cases, alpha: alpha))
    monkeypatch.setattr(regime, "export_slider", lambda *a: a[-1])
    monkeypatch.setattr(regime, "export_fixed", lambda *a, **k: pytest.fail("unsafe fallback"))
    statuses = iter(["fail", "pass", "pass"])
    def verify(*args, **kwargs):
        assert args[1] == "confirmation" and args[6] == .8125
        assert kwargs["panel_size"] == 4 and kwargs["policy"]["minimum_effect"] == .75
        return dict(status=next(statuses))
    monkeypatch.setattr(regime, "verify_panel", verify)
    def export(previous=None):
        return regime.export_searched(tmp_path, SimpleNamespace(runtime=None), spec, dict(raw=RAW),
                                      7, {}, TURBO, 16, None, reader, unit=.5, previous_export=previous, **options)
    with pytest.raises(Unmeasured, match="confirmation"):
        export()
    assert max(calls) == 1.5 and .8125 in calls
    reader.panel = lambda *a: pytest.fail("reopened the held-out selection")
    result = export()
    assert result["alpha"] == export(result)["alpha"] == .8125
    assert result["working"] == result["clear"] == 4
    assert result["qualification"]["status"] == "passed"
    assert [a * .5 for a, _ in result["trials"]] == calls


def test_clarity_abstention_keeps_diagnostics_separate_from_selection(regime, tmp_path):
    def panel(pool, cases, a):
        last = {1.: observed(state="ambiguous"), 2.: observed(state="fail"),
                2.5: observed(matched=None)}.get(a, observed(.6))
        return dict(working=4, rows=dict(zip(cases, [observed(), observed(), observed(.7), last])))
    result = regime.search(tmp_path, lambda _, a: a, None, SimpleNamespace(panel=panel),
                           7, RAW, PANEL, hillclimb=True)
    assert result["alpha"] is result["search"] is None and result["rows"] == {}
    assert all(s is None or s < 0 for a, s in result["trials"])
    assert all(dict(result["trials"])[a] is None for a in (1., 2., 2.5))
    diagnostic = result["best_clear_diagnostic"]
    assert diagnostic["eligible"] is False and diagnostic["clear"] == 2
    assert diagnostic["reason"] == "below_minimum_clear"


def test_confirmation_requires_the_same_fractions_and_binds_policy(regime, tmp_path):
    from lumen_studio.contracts import atomic_json, file_hash
    atomic_json(tmp_path / "decision-provider.json", {"provider": "fixture"})
    path = tmp_path / "image"
    path.write_bytes(b"fixture")
    image = dict(path=str(path), sha256=file_hash(path))
    cases = {str(i): dict(off=image) for i in range(16)}
    scenes = [{"id": key} for key in cases]
    calls = []
    def panel(pool, cases, on, confirmation):
        assert confirmation
        calls.append(on)
        rows = {key: dict(observed(.8 if int(key) < 11 else .6), on=image) for key in cases}
        return dict(status="pass", working=16, rows=rows)
    reader = SimpleNamespace(questions={"effect": "fixture"}, panel=panel, baseline_cases=lambda _: cases)
    def verify(minimum_clear):
        policy = regime.strength_policy(hillclimb=True, minimum_clear=minimum_clear)
        return regime.verify_panel(tmp_path, "confirmation", scenes, SimpleNamespace(identity="fixture"),
                                   RAW, 7, 1., reader, None, lambda cases, alpha: image,
                                   policy=policy, panel_size=4)
    result = verify(3)
    assert result["required_clear"] == 12 and result["required_working"] == 8
    assert result["clear"] == 11 and result["status"] == "fail" and result["studio_status"] == "pass"
    assert verify(3) == result and len(calls) == 1
    assert verify(2)["status"] == "pass" and len(calls) == 2


@pytest.mark.parametrize("bad", [dict(minimum_effect=.35), dict(minimum_effect=1.1), dict(hillclimb=1),
                                 dict(minimum_clear=0), dict(minimum_clear=5), dict(tolerance=0), dict(grid=GRID)])
def test_invalid_clarity_configuration_never_renders(regime, tmp_path, bad):
    with pytest.raises(ValueError):
        regime.search(tmp_path, lambda *a: pytest.fail("render"), None, None, 7, RAW, PANEL,
                      **dict({"hillclimb": True}, **bad))


def test_effect_reader_identity_prevents_stale_teacher_and_off_reuse(regime, tmp_path):
    def drawing(effect):
        return regime.DrawingReader(tmp_path / "tiles", intended_effect=effect)
    regime.bind_drawing_reader(tmp_path, drawing(None))
    assert not (tmp_path / "drawing-reader-identity.json").exists()
    regime.bind_drawing_reader(tmp_path, drawing("Stained glass"))
    (tmp_path / "search-scenes.json").write_text("{}")
    regime.bind_drawing_reader(tmp_path, drawing("Stained glass"))
    for other in (None, "Fluffy"):
        with pytest.raises(ValueError, match="rubric changed"):
            regime.bind_drawing_reader(tmp_path, drawing(other))
    former = tmp_path / "legacy"
    former.mkdir()
    (former / "teachers.json").write_text("{}")
    with pytest.raises(ValueError, match="no matching drawing rubric"):
        regime.bind_drawing_reader(former, drawing("Stained glass"))

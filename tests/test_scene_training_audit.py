from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lumen_studio.contracts import atomic_json, file_hash
from lumen_studio.study import training
from lumen_studio.study.outputs import Unmeasured, read
from lumen_studio_scoped.training import file_pin


@pytest.fixture
def regime(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "research/vibe-regime"))
    import regime
    return regime


def test_legacy_full_field_includes_explicit_cue_at_every_position():
    from lumen_studio.study.boss_targets import field_context, target_field, BLENDED_SCENE_METHOD
    runtime = SimpleNamespace(device="cpu", encode=lambda prompt: {"evening": 4.}[prompt],
                              predict=lambda latent, timestep, embedding: torch.full_like(latent, embedding))
    row = dict(selection={k: dict(output=dict(sha256=k)) for k in ("positive", "neutral")})
    recipe = dict(method=BLENDED_SCENE_METHOD, rows={"positive": dict(neutral_sha256="neutral", explicit="evening")})
    context = field_context(runtime, recipe, None, row, (2, 2))
    before = torch.zeros(2, 2)
    after = torch.tensor([[.5, 1.], [1.5, 2.]])
    for position in range(10):
        result = target_field(runtime, dict(position=position, timestep=position, latent=before), before, after, context)
        torch.testing.assert_close(result, after * .65 + 4. * .35)

    # A cue cancelling the positive direction contributes no residual dose.
    runtime.predict = lambda latent, timestep, embedding: -after * (.65 / .35)
    for position in (0, 9):
        result = target_field(runtime, dict(position=position, timestep=position, latent=before), before, after, context)
        torch.testing.assert_close(result, before, rtol=0, atol=1e-6)


def test_resume_uses_the_target_recipe_that_produced_the_checkpoint(tmp_path, regime):
    def freeze(where, layout):
        atomic_json(where / "targets/index.json", {"identity": {"layout": layout}})
    assert regime.training_targets(tmp_path) == (tmp_path, regime.SCENE_METHOD)
    freeze(tmp_path, regime.BLENDED_SCENE_LAYOUT)
    assert regime.training_targets(tmp_path) == (tmp_path, regime.BLENDED_SCENE_METHOD)
    freeze(tmp_path, "final-boss/late-cues-v1")
    migrated = tmp_path / regime.VERSION
    assert regime.training_targets(tmp_path) == (migrated, regime.SCENE_METHOD)
    freeze(migrated, regime.BLENDED_SCENE_LAYOUT)
    assert regime.training_targets(tmp_path) == (migrated, regime.BLENDED_SCENE_METHOD)
    freeze(migrated, regime.SCENE_LAYOUT)
    assert regime.training_targets(tmp_path) == (migrated, regime.SCENE_METHOD)


@pytest.mark.parametrize("edit_scale", [None, 4.5])
def test_winning_image_prompt_and_seed_build_both_teaching_paths(tmp_path, edit_scale):
    from contextlib import nullcontext
    from lumen_studio.study.boss_targets import SCENE_METHOD, add_boss_scenes
    from lumen_studio.model_profiles import TURBO
    seed = 70001 + 104729
    prompts = {"empty shop": 1.0, "marbles on the shop floor": 3.0}
    def noise(actual_seed, width, height):
        assert (actual_seed, width, height) == (seed, 512, 512)
        return torch.zeros((2, 2))
    runtime = SimpleNamespace(identity={"model": "fixture"}, device="cpu", sampling=TURBO,
        mixer=SimpleNamespace(scales=lambda _: nullcontext()), noise=noise,
        scheduler=lambda n: SimpleNamespace(timesteps=range(n)),
        encode=lambda text: torch.tensor(prompts[text]),
        predict=lambda latent, step, embedding: latent + step + embedding,
        step=lambda scheduler, velocity, timestep, latent: latent + velocity)
    def image(side):
        path = tmp_path / side
        path.write_bytes(side.encode())
        return {"path": str(path), "sha256": file_hash(path)}
    scene = dict(neutral="empty shop", positive="marbles on the shop floor",
                 explicit="an unjudged cue from an older prompt plan", seed=seed,
                 neutral_image=image("off"), positive_image=image("winner"))
    cache = add_boss_scenes(runtime, None, tmp_path / "targets", {"shop": scene},
                            whole_scene=True, variation="marbles", edit_scale=edit_scale)
    recipe = cache.index["identity"]["field_recipe"]
    assert recipe["method"] == SCENE_METHOD and "explicit" not in next(iter(recipe["rows"].values()))
    assert len(cache) == 2 * TURBO.steps
    assert training.check_native_cache(runtime, cache, {
        "model_identity": runtime.identity, "cache_fingerprint": cache.index["fingerprint"], "response_shape": [2, 2],
    })
    for record in cache:
        assert record["row"]["selection"]["positive"]["output"] == dict(
            scene["positive_image"], prompt=scene["positive"], seed=seed)
        off = runtime.predict(record["latent"], record["timestep"], prompts[scene["neutral"]])
        winner = runtime.predict(record["latent"], record["timestep"], prompts[scene["positive"]])
        assert torch.equal(record["neutral"], off)
        assert torch.equal(record["positive"], off + (winner - off) * (edit_scale or 1))


def test_unmeasured_off_never_scores_and_requested_lighting_is_allowed(regime, tmp_path):
    from PIL import Image
    from particle_sliders.candidate_failure import FileRecord
    asked = regime.questions.build("Soft evening light")
    assert set(asked) == {"effect", "pair", "rubric"}
    img = tmp_path / "studio.png"
    Image.new("RGB", (256, 256)).save(img)
    ref = asdict(FileRecord.from_path(img))
    calls = []
    def decide(images, state, questions):
        calls.append((len(images), set(questions)))
        return {next(iter(questions)): 1.}
    reader = regime.SceneReader(SimpleNamespace(
        judge=SimpleNamespace(_decide=decide), drawing=SimpleNamespace(broken=lambda p: .02),
        integrity=SimpleNamespace(check=lambda _: {"status": "pass"})), asked)
    baseline = dict(effect=None, broken=.02, structure="pass")
    assert reader.measure(ref, ref, baseline)["case"] is None
    row = reader.measure(ref, ref, baseline | {"effect": .1})
    assert row["case"] == pytest.approx(.98)
    assert calls == [(1, {"effect"}), (2, {"matched"})] * 2


def test_collection_cap_shared_off_and_resume(regime, tmp_path, monkeypatch):
    monkeypatch.setattr(regime, "LIMIT", 1)
    scene = dict(id="hall", neutral="before", seed=1, framing="wide", treatments=[
        dict(positive=f"after {n}", explicit=f"cue {n}") for n in range(3)])
    spec = dict(teaching=[scene], vibe="lighting")
    png = tmp_path / "image.png"
    png.write_bytes(b"fixture")
    out = SimpleNamespace(root=tmp_path, image=lambda *args: file_pin(png))
    calls = []
    def baseline(ref):
        calls.append(ref)
        return dict(effect=.1, structure="pass", broken=0.)
    def measure(off, on, baseline):
        return dict(original=.1, boss=.9, matched=.9, quality=1, case=1,
                    baseline_structure="pass", candidate_structure="fail" if len(calls) <= 2 else "pass")
    reader = SimpleNamespace(single=baseline, measure=measure)
    with ThreadPoolExecutor(2) as pool:
        with pytest.raises(RuntimeError, match="after 2 teacher rounds"):
            regime.collect(out, spec, pool, reader, 2)
        assert len(calls) == 2 and not (tmp_path / "teachers.json").exists()
        with pytest.raises(RuntimeError, match="after 2 teacher rounds"):
            regime.collect(out, spec, pool, reader, 2)
        result = regime.collect(out, spec, pool, reader, 3)
    assert len(calls) == 3 and len(result["kept"]) == 1
    assert result["kept"]["hall"]["seed"] == 1 + 104729 * 2


def test_collection_uses_the_requested_pair_count(regime, tmp_path):
    spec = dict(vibe="fixture", teaching=[
        dict(id=str(i), seed=i, framing="wide", neutral=f"off-{i}",
             treatments=[dict(positive=f"on-{i}")]) for i in range(10)])
    png = tmp_path / "image.png"
    png.write_bytes(b"fixture")
    out = SimpleNamespace(root=tmp_path, image=lambda *args: file_pin(png))
    reader = SimpleNamespace(
        single=lambda image: dict(effect=.1, broken=0, structure="pass"),
        measure=lambda *args: dict(original=.1, boss=.9, matched=.9, quality=1, case=1,
                                   baseline_structure="pass", candidate_structure="pass"))
    with ThreadPoolExecutor(2) as pool:
        result = regime.collect(out, spec, pool, reader, limit=8)
        assert result["selection"]["limit"] == len(result["kept"]) == 8
        assert regime.collect(out, spec, pool, reader, limit=8) == result
        with pytest.raises(ValueError, match="specification changed"):
            regime.collect(out, spec, pool, reader, limit=9)


@pytest.mark.parametrize("interrupt", [False, True])
def test_collection_screens_sixteen_starts_before_any_treatment(regime, tmp_path, interrupt):
    spec = dict(vibe="fixture", teaching=[
        dict(id=str(index), framing="wide", seed=index + 1, neutral=f"off-{index}",
             treatments=[dict(positive=f"on-{index}-{variant}", explicit="cue") for variant in range(3)])
        for index in range(18)
    ])
    events = []

    def image(prompt, seed):
        nonlocal interrupt
        if prompt.startswith("on-"):
            assert sum(event == "approved" for event in events) == 16
            assert prompt.split("-")[1] not in ("0", "1")
            if interrupt:
                interrupt = False
                raise OSError("render interrupted")
        events.append(prompt)
        path = tmp_path / prompt
        path.write_text(prompt)
        return file_pin(path)

    def baseline(ref):
        status = "ambiguous" if Path(ref["path"]).name in ("off-0", "off-1") else "pass"
        if status == "pass":
            events.append("approved")
        return dict(effect=.1, broken=.02, structure=status)

    def measure(off, on, before):
        return dict(original=.1, boss=.9, quality=.9, matched=.9, case=.7,
                    baseline_structure="pass", candidate_structure="pass")

    with ThreadPoolExecutor(4) as pool:
        out = SimpleNamespace(root=tmp_path, image=image)
        reader = SimpleNamespace(single=baseline, measure=measure)
        if interrupt:
            with pytest.raises(OSError, match="render interrupted"):
                regime.collect(out, spec, pool, reader)
            assert len(read(tmp_path / "teacher-rounds.json")["starting_images"]) == 16
        result = regime.collect(out, spec, pool, reader)
    assert len(result["kept"]) == 16
    assert sum(event.startswith("off-") for event in events) == 18
    assert sum(event.startswith("on-") for event in events) == 48
    assert sum(row["options"] == [] for row in result["record"]) == 2


def test_default_collection_replaces_exhausted_scenes_and_keeps_admitted_teachers(regime, tmp_path, monkeypatch):
    import teacher_extension

    monkeypatch.setattr(regime, "LIMIT", 2)
    spec = {
        "vibe": "fixture",
        "prompt_writer": {"model": "fixture", "instructions": "Author scenes."},
        "search": [{"neutral": "held-out composition"}],
        "teaching": [
            dict(id=name, seed=17, framing="wide", neutral=f"{name} plain",
                 treatments=[dict(positive=f"{name} positive", explicit=f"{name} cue")])
            for name in ("qualified", "exhausted")
        ],
    }
    rendered = []
    def image(prompt, seed):
        rendered.append((prompt, seed))
        path = tmp_path / (prompt + ".png")
        path.write_bytes(prompt.encode())
        return file_pin(path)

    def measure(_off, on, _baseline):
        qualified = Path(on["path"]).stem.startswith(("qualified", "new 2"))
        return dict(original=.1, boss=.85, matched=.9, quality=.9, case=.5,
                    baseline_structure="pass", candidate_structure="pass" if qualified else "fail")

    authored = []
    def ask(writer, inputs, *, provider):
        assert teacher_extension.NEUTRAL_GUIDANCE in writer["instructions"]
        assert {"held-out composition", "qualified plain", "exhausted plain"} <= set(inputs["previous_neutrals_to_avoid"])
        assert inputs["admitted_pair_examples"][0]["neutral"] == "qualified plain"
        (anchor,) = inputs["scenes"]
        assert "portrait" in anchor["framing"]
        authored.append(anchor["id"])
        prefix = f"new {len(authored)}"
        return writer["model"], {"scenes": [
            dict(id=anchor["id"], neutral=prefix + " plain",
                 treatments=[dict(positive=f"{prefix} positive {i}", explicit=f"{prefix} cue {i}")
                             for i in range(3)])
        ]}

    monkeypatch.setattr(teacher_extension, "request_batch", ask)
    out = SimpleNamespace(root=tmp_path, image=image)
    reader = SimpleNamespace(single=lambda _: dict(effect=.1, structure="pass", broken=0.), measure=measure)
    with ThreadPoolExecutor(2) as pool:
        with pytest.raises(RuntimeError, match="after 8 teacher rounds"):
            regime.collect(out, spec, pool, reader, 8)
        old = read(tmp_path / "teacher-rounds.json")["kept"]["qualified"]
        rendered.clear()
        result = regime.collect(out, spec, pool, reader)
        assert regime.collect(out, spec, pool, reader) == result
    assert result["kept"]["qualified"] == old
    assert authored == ["teaching-extra-000009-01", "teaching-extra-000010-01"]
    assert set(result["kept"]) == {"qualified", authored[-1]}
    assert all(prompt.startswith("new ") for prompt, _ in rendered)


def test_empty_teacher_batch_relaxes_vibe_and_keeps_other_checks(regime):
    from teacher_selection import adaptive_selection

    def row(name, effect, *, structure="pass", matched=.9, status="measured"):
        scores = dict(original=.1, boss=effect, quality=.9, matched=matched,
                      reading_status=status, baseline_structure="pass", candidate_structure=structure, case=.4)
        return dict(scene=name, seed=7, framing="close", neutral=dict(path="off", sha256="a"),
                    options=[dict(positive=name, explicit=name + " cue", image=dict(path="on", sha256="b"),
                                  **scores)])

    policy = dict(batch_size=3, attempts=0, admitted=0, minimum_score=75, changes=[])
    candidates = [
        row("unknown", .99, status="unmeasured"), row("broken", .99, structure="fail"),
        row("unmatched", .99, matched=.1), row("clear", .72),
    ]
    scenes = {r["scene"]: {"neutral": "plain"} for r in candidates}
    prior = []
    kept = adaptive_selection(policy, prior, candidates, scenes, {}, 2)
    assert set(kept) == {"clear"}
    assert policy["changes"] == [{"after": 4, "previous": 75, "current": 70}]
    assert len(prior) == 4


@pytest.mark.parametrize("peak", [.3, 3.4])
def test_scene_search_brackets_real_peak_and_excludes_failed_strengths(regime, tmp_path, peak):
    def panel(pool, cases, alpha):
        score = 1 if alpha >= 4 else .8 / (1 + abs(peak-alpha))
        row = dict(baseline_structure="pass", candidate_structure="fail" if alpha >= 4 else "pass",
                   original=.1, boss=.1 + score)
        return dict(status="fail", working=0, rows={case: row for case in cases})
    result = regime.search(tmp_path, lambda cases, alpha: alpha, None, SimpleNamespace(panel=panel), 448,
                           {"sha256": "weights"}, {"case": "OFF"})
    assert result["alpha"] == pytest.approx(peak, abs=1/32)
    assert result["working"] == 0
    missing = regime.search(tmp_path, lambda *a: None, None, SimpleNamespace(panel=lambda *a: dict(status="unmeasured")),
                            448, {"sha256": "different weights"}, {"case": "OFF"})
    assert missing["alpha"] is None and all(score is None for _, score in missing["trials"])


def test_slider_publish_replaces_entire_bundle_on_continuation(regime, tmp_path, monkeypatch):
    import slider_export
    monkeypatch.setattr(slider_export, "exchange", lambda *_: pytest.fail("New runs must use portable rename"))
    def publish(step, corrupt=False):
        path = tmp_path / f"RAW{step}.safetensors"
        path.write_bytes(str(step).encode())
        raw = asdict(file_pin(path))
        for suffix, key in ((".engine.json", "sha256"), (".scoped.json", "native_RAW_sha256")):
            atomic_json(path.with_suffix(suffix), {key: "wrong" if corrupt else raw["sha256"], "completed_steps": step})
        return regime.export_slider(tmp_path, "../../80s/90s anime", raw, .5, step,
                                    lambda p: p.write_bytes(str(step).encode()), dict(
                                        updates=step, raw=raw, samples={"sheet": str(tmp_path / "slider/samples.jpg")}))
    weights = publish(448)
    assert weights.parent == tmp_path / "slider"
    assert publish(640) == weights and weights.read_bytes() == b"640"
    with pytest.raises(ValueError, match="selected RAW"):
        publish(700, corrupt=True)
    assert read(weights.parent / "use.json")["raw_sha256"] == file_hash(weights)
    assert all(read(weights.with_suffix(s))["completed_steps"] == 640 for s in (".scoped.json", ".engine.json"))
    assert read(tmp_path / "result.json")["updates"] == 640
    assert (weights.parent / "samples.jpg").read_bytes() == b"640"
    archived, = (tmp_path / "previous-sliders").iterdir()
    assert read(archived / "use.json")["updates"] == 448
    historic = read(tmp_path / "result-448.json")
    assert read(archived / "result.json") == historic
    assert Path(historic["slider"]).read_bytes() == Path(historic["samples"]["sheet"]).read_bytes() == b"448"
    assert file_hash(historic["slider"]) == historic["raw"]["sha256"]
    generation = weights.parent.resolve()
    publish(640)
    assert weights.parent.resolve() == generation and len(list((tmp_path / "previous-sliders").iterdir())) == 1


def test_provider_normalizes_typed_scores_and_retries_transients(monkeypatch, tmp_path):
    from urllib.error import HTTPError
    from lumen_studio.study import judge, working_score
    responses = iter([HTTPError("test", 503, "", {}, None), None,
                      {"answers": {"broken_drawing": {"type": "score", "score": 3}}}])
    monkeypatch.setattr(judge.time, "sleep", lambda _: None)
    provider = SimpleNamespace(config={"model": "first"}, decide=lambda *args: next(responses))
    for _ in range(2):
        assert working_score.DrawingReader(tmp_path, provider=provider).tile(b"x") == .75
    provider.config = {"model": "second"}
    for value in (None, {"broken_drawing": float("nan")}, {"broken_drawing": 4}, {"wrong": 1}):
        provider.decide = lambda *_, v=value: v
        assert working_score.DrawingReader(tmp_path, provider=provider).tile(b"x") is None


@pytest.mark.parametrize("preview_only", [False, True])
def test_shifted_milestone_exports_restored_raw_and_reaches_odd_budget(tmp_path, monkeypatch, preview_only):
    rates = dict(g=.01, d=.02, particle=.03)
    arm = training.arm_path(tmp_path, rates)
    cache = SimpleNamespace(index=dict(identity={"variation": "scene"}, fingerprint="cache"))
    def pin(name):
        path = tmp_path / name
        path.write_text(name)
        return file_pin(path)
    atomic_json(arm / "cursor.json", dict(step=3, full=asdict(pin("FULL3")), rates=rates))
    owner = SimpleNamespace(step=3, game=SimpleNamespace(recipe=SimpleNamespace(
        effective_critic_formulation="unified_v22", optimizer_family="unified_v22_equil",
        prior_regularizer="unified_v22", ema_decay=0.0)), entry_RAW=pin("RAW3"))
    def update():
        owner.step += 1
        return dict(step=owner.step)
    def resume(*args, **kw):
        assert kw["mode"] == "resume" and kw["total_steps"] == 7
        return owner
    owner.close = lambda: None
    owner.save = lambda: pin(f"FULL{owner.step}")
    owner.export = lambda unused: pin(f"RAW{owner.step}")
    owner.update = update
    monkeypatch.setattr(training, "open_training", resume)
    monkeypatch.setattr(training, "resolve_rates", lambda *a: rates)
    watched = []
    def compare(cases, variation, raw, alpha, profile, *, owner, integrity_only):
        watched.append((Path(raw.path).name, integrity_only))
        return dict(raw=asdict(raw), mean_gain=.3, status="pass")
    def preview(raw, variation, owner):
        watched.append(Path(raw.path).name)
        if Path(raw.path).name == "RAW3":
            raise RuntimeError("sample render failed")
        return []
    outputs = SimpleNamespace(root=tmp_path, runtime=None, compare=compare)
    result = training.train(outputs, cache, {"steps": ["studio"]}, rates, 7, "fit", schedule_horizon=4,
                            preview=preview if preview_only else None)
    if preview_only:
        assert watched == ["RAW3", "RAW5", "RAW7"]
        assert read(arm / "previews/3.json")["pairs"] == []
        assert read(arm / "previews/3.json")["preview_status"] == "unavailable"
        # Continuing a finished budget must retry just the missing image using its
        # committed RAW. The optimizer and successful empty previews stay closed.
        monkeypatch.setattr(training, "open_training", lambda *a, **kw: pytest.fail("replayed optimizer"))
        inference = SimpleNamespace(close=lambda: None)
        monkeypatch.setattr(training, "open_inference", lambda *a, **kw: inference)
        retries = []
        def repaired(raw, variation, active):
            assert active is inference
            retries.append(Path(raw.path).name)
            return [dict(case="watched")]
        for _ in range(2):
            training.train(outputs, cache, {}, rates, 7, "fit", preview=repaired)
        assert retries == ["RAW3"]
        assert read(arm / "previews/3.json")["pairs"] == [dict(case="watched")]
        # A valid RAW from a different update cannot stand in for the committed final RAW.
        receipt = arm / "previews/7.json"
        saved = read(receipt)
        atomic_json(receipt, dict(saved, raw=asdict(pin("different-RAW"))))
        with pytest.raises(ValueError, match="committed update"):
            training.train(outputs, cache, {}, rates, 7, "fit", preview=repaired)
        atomic_json(receipt, saved)
        atomic_json(arm / "failure.json", {"step": 7})
        with pytest.raises(training.Catastrophe):
            training.train(outputs, cache, {}, rates, 8, "fit", preview=repaired)
    else:
        assert watched == [("RAW3", True), ("RAW5", True), ("RAW7", False)]
    assert result["raw"] == asdict(file_pin(tmp_path / "RAW7"))
    assert read(arm / "updates/000003.json")["raw"] == asdict(owner.entry_RAW)


def test_matched_gain_reservation_and_replay_exclude_broken_strength(tmp_path):
    from lumen_studio.study.objectives import MATCHED_GAIN
    raw_file = tmp_path / "RAW"
    raw_file.write_bytes(b"test")
    raw = file_pin(raw_file)
    cases = [dict(prompt="test", seed=1)]
    def compare(panel, variation, source, alpha, profile, **kw):
        return dict(raw=asdict(raw), alpha=alpha, gains=[alpha]*10, profile=profile,
                    status="pass" if alpha <= 1 else "fail", mean_gain=alpha,
                    pairs=[dict(case=c) for c in panel])
    out = SimpleNamespace(root=tmp_path, objective=MATCHED_GAIN, compare=compare)
    best = training.calibrate_constant(out, {"steps": cases}, "test", raw)
    assert best["alpha"] == 1 and best["status"] == "pass"
    training.validate_calibration(tmp_path, best, cases, out)
    assert all(v is None for a, v in read(tmp_path / "strengths-reservation.json")["trials"] if a > 1)


@pytest.mark.parametrize("mode", ["fixed", "searched", "uncertain_search", "all_damaged"])
def test_regime_exports_weights_independently_of_qualification(regime, tmp_path, monkeypatch, mode):
    """Exercise the live driver's training, search, verification and continuation boundaries."""
    monkeypatch.setenv("ANIMA_EXPORT_POLICY", "raw")  # Archival byte-only checkpoints in this fixture.
    from contextlib import contextmanager
    from PIL import Image

    phrase = "80s/90s evening light"
    base = dict(id="kitchen", neutral="kitchen", seed=17, framing="wide")
    scenes = {group: [dict(base, id=group, neutral=group)]
              for group in ("search", "ranking", "confirmation", "watched")}
    scenes["teaching"] = [dict(base, treatments=[dict(positive="evening kitchen", explicit="glowing kitchen")])]
    spec = dict(vibe=phrase, **scenes)
    model = dict(model="turbo fixture")
    from lumen_studio.model_profiles import non_turbo
    profile = non_turbo()
    monkeypatch.setattr("lumen_studio.model_profiles.model_profile", lambda _: profile)
    monkeypatch.setattr("lumen_studio.provenance.model_identity", lambda _: model)
    runtime = SimpleNamespace(close=lambda: None, identity=model, sampling=profile)
    # A guided model is taught its edit at CFG times the raw size, so the matching gain is 1 / CFG.
    unit = 1 / profile.cfg
    observed = []
    monkeypatch.setattr(regime, "current_spec", lambda *a, **kw: spec)
    monkeypatch.setattr(regime, "open_runtime", lambda **k: runtime)
    monkeypatch.setattr(regime, "LIMIT", 1)
    monkeypatch.setattr(regime.FrameIntegrity, "calibrate", lambda _: {"passed": True})
    def picture(self, prompt, seed, **kwargs):
        if prompt == "watched" and kwargs.get("raw"):
            # The quick preview search tries multiples of the matching gain.
            multiple = round(kwargs["gains"][0] / unit, 6)
            assert multiple in {.75, 1.0, 1.25, 2.0} and kwargs["gains"] == [kwargs["gains"][0]] * profile.steps
            prompt += f"-{multiple}"
        path = self.root / (prompt + ".png")
        Image.new("RGB", (256, 256)).save(path)
        return file_pin(path)
    monkeypatch.setattr(regime.Outputs, "image", picture)
    def single(self, image):
        effect = .7 if Path(image["path"]).stem == "watched-2.0" else .1
        return dict(effect=effect, structure="pass", broken=0.)
    monkeypatch.setattr(regime.SceneReader, "single", single)
    failed = {"search"} if mode == "all_damaged" else set()
    def measure(self, off, on, baseline):
        group = Path(off["path"]).stem
        observed.append(group)
        if mode == "uncertain_search" and group == "search":
            return dict(on=on, original=.1, boss=.9, candidate_structure="ambiguous",
                        baseline_structure="pass", quality=.9, matched=.9, case=0.)
        return dict(on=on, original=.1, boss=.9, candidate_structure="fail" if group in failed else "pass",
                    baseline_structure="pass", quality=1., matched=1., case=0. if group in failed else 1.)
    monkeypatch.setattr(regime.SceneReader, "measure", measure)
    def targets(runtime, parent, destination, teachers, *, variation, whole_scene, edit_scale, scene_method):
        assert scene_method == regime.SCENE_METHOD and teachers["kitchen"]["positive"] == "evening kitchen"
        assert teachers["kitchen"]["seed"] == base["seed"]
        assert whole_scene and list(teachers) == ["kitchen"] and edit_scale == profile.cfg
        return "scene targets"
    monkeypatch.setattr(regime, "add_boss_scenes", targets)
    def train(out, cache, panels, rates, updates, phase, **kw):
        assert cache == "scene targets" and not panels
        asked = regime.questions.build(phrase)["effect"]
        assert out.score_state == asked["state"] and out.rubric == asked["questions"]["effect"]
        weights = tmp_path / f"raw{updates}.safetensors"
        weights.write_bytes(f"step {updates}".encode())
        raw = asdict(file_pin(weights))
        (preview,) = kw["preview"](file_pin(weights), "scene targets", None)
        assert preview["case"] == "watched" and preview["seed"] == 17
        assert preview["strength"] == pytest.approx(2.0 * unit)
        for ext, key in ((".engine.json", "sha256"), (".scoped.json", "native_RAW_sha256")):
            atomic_json(weights.with_suffix(ext), {key: raw["sha256"], "completed_steps": updates})
        return dict(raw=raw, pairs=[preview])
    monkeypatch.setattr(regime, "train", train)
    @contextmanager
    def load(rt, out, updates, raw):
        yield lambda cases, alpha: {k: asdict(out.image(f"on-{k}-{alpha}", c["seed"])) for k, c in cases.items()}
    monkeypatch.setattr(regime, "loaded", load)
    monkeypatch.setenv("ANIMA_REGIME_UPDATES", "7")
    monkeypatch.setenv("ANIMA_REGIME_ALPHA_SEARCH", "0" if mode == "fixed" else "1")
    timing = []
    @contextmanager
    def during_fit():
        timing.append("start")
        yield
        assert (tmp_path / "raw7.safetensors").is_file()
        assert not (tmp_path / "result.json").exists()
        timing.append("end")
    regime.run(tmp_path, phrase, fit_context=during_fit())
    assert timing == ["start", "end"]
    result = read(tmp_path / "result.json")
    if mode == "fixed":
        assert result["alpha"] == result["strength_unit"] == unit
        assert result["strength_mode"] == "fixed" and result["updates"] == 7
        assert Path(result["samples"]["on"]["watched"]["path"]).stem == f"on-watched-{unit}"
        assert (tmp_path / "slider" / "samples.jpg").is_file()
        assert not (tmp_path / "search").exists() and not (tmp_path / "verification").exists()
        assert observed == ["kitchen"]
        return
    if mode == "all_damaged":
        assert result["alpha"] == unit and result["qualification"]["status"] == "failed"
        assert result["damaged_strengths"] and set(result["damaged_strengths"]) == {alpha for alpha, _ in result["trials"]}
        assert "confirmation" not in observed
        assert (tmp_path / "slider" / "samples.jpg").is_file()
        return
    assert result["confirmation"]["status"] == "pass" and result["qualification"]["status"] == "passed" and result["updates"] == 7
    if mode == "uncertain_search":
        assert result["search_status"] == "unmeasured"
        return
    # The search walks multiples of the matching gain and reports the gain it would apply.
    assert result["strength_unit"] == unit
    assert any(multiple * unit == pytest.approx(result["alpha"]) for multiple, _ in result["trials"])
    assert "kitchen" in observed and "confirmation" in observed
    # Retrying publication must not let a judge outage overturn a finished panel.
    observed.clear()
    regime.run(tmp_path, phrase)
    assert "confirmation" not in observed
    assert read(tmp_path / "result.json") == result
    real_export = regime.export_slider
    attempts = []
    def interrupted_export(*args):
        attempts.append(args[-1]["strength_mode"])
        raise OSError("interrupted bundle write")
    monkeypatch.setattr(regime, "export_slider", interrupted_export)
    with pytest.raises(OSError, match="interrupted bundle write"):
        regime.run(tmp_path, phrase)
    assert attempts == ["searched"]
    assert read(tmp_path / "result.json") == result
    monkeypatch.setattr(regime, "export_slider", real_export)
    arm = training.arm_path(tmp_path, result["rates"])
    atomic_json(arm / "previews/7.json", {"step": 7, "raw": result["raw"]})
    atomic_json(tmp_path / "targets/index.json", {"identity": {"layout": regime.SCENE_LAYOUT,
                "field_recipe": {"edit_scale": profile.cfg}}})
    observed.clear()
    with monkeypatch.context() as replay:
        for name in ("train", "collect", "add_boss_scenes"):
            replay.setattr(regime, name, lambda *a, **kw: pytest.fail("restarted training during verification"))
        replay.setenv("ANIMA_REGIME_UPDATES", "448")
        regime.run(tmp_path, phrase, verify_saved=True)
        def outage(*args):
            raise Unmeasured("reader offline")
        replay.setattr(regime, "search_cases_for_run", outage)
        replay.setattr(regime, "export_fixed", lambda *a, **kw: pytest.fail("changed the measured gain on outage"))
        regime.run(tmp_path, phrase, verify_saved=True)
    assert observed == [] and read(tmp_path / "result.json") == result
    failed.add("confirmation")
    monkeypatch.setenv("ANIMA_REGIME_UPDATES", "11")
    regime.run(tmp_path, phrase)
    failed_fit = read(tmp_path / "result.json")
    assert failed_fit["qualification"]["status"] == "failed" and failed_fit["updates"] == 11
    assert read(tmp_path / "slider/use.json")["raw_sha256"] == file_hash(failed_fit["slider"])
    check = read(tmp_path / "verification/11/confirmation.json")
    assert check["status"] == "fail" and check["alpha"] == failed_fit["alpha"]

    # The retained-checkpoint curve must try and rank the same physical gains as the final search.
    historic = tmp_path / "curve/11.json"
    atomic_json(historic, {"previous_unscaled_curve": True})
    atomic_json(tmp_path / "targets/index.json", {"identity": {"layout": regime.SCENE_LAYOUT,
                                                             "field_recipe": {"edit_scale": profile.cfg}}})
    atomic_json(training.arm_path(tmp_path, failed_fit["rates"]) / "previews/11.json", {"raw": failed_fit["raw"]})
    monkeypatch.setattr(regime, "collect", lambda *a, **kw: pytest.fail("recollected teachers for replay"))
    monkeypatch.setattr(regime, "add_boss_scenes", lambda *a, **kw: pytest.fail("rebuilt frozen targets"))
    monkeypatch.setenv("ANIMA_REGIME_CURVE", "11")
    regime.run(tmp_path, phrase)
    curve = read(tmp_path / "curve/guided/11.json")
    assert curve["alpha"] == failed_fit["alpha"] and curve["strength_unit"] == unit
    assert Path(curve["rows"]["ranking"]["on"]["path"]).stem == f"on-ranking-{curve['alpha']}"
    assert read(historic) == {"previous_unscaled_curve": True}


def test_held_out_retry_preserves_measurements_and_binds_each_verdict(regime, tmp_path):
    runtime = SimpleNamespace(identity={"model": "prepared"})
    raw = {"sha256": "saved"}
    atomic_json(tmp_path / "decision-provider.json", {"provider": "fixture"})
    def image(name):
        p = tmp_path / name
        p.write_bytes(name.encode())
        return asdict(file_pin(p))
    off, on = image("off"), image("on")
    cases = {"case": {"off": off}}
    states = iter(["unmeasured", "pass", "fail"])
    calls = []
    def panel(pool, selected, images, confirmation, previous=None):
        calls.append(images)
        return dict(status=next(states), rows={"case": {"on": on}})
    reader = SimpleNamespace(questions={"effect": "fixture"}, panel=panel, baseline_cases=lambda _: cases)
    def verify(alpha):
        return regime.verify_panel(tmp_path, "confirmation", [{"id": "case"}], runtime, raw, 7, alpha,
                                   reader, None, lambda cases, gain: {"case": on})
    assert verify(.5)["status"] == "unmeasured"
    assert verify(.5)["status"] == verify(.5)["status"] == "pass"
    assert verify(.75)["status"] == verify(.75)["status"] == "fail"
    folder = tmp_path / "verification/7"
    assert {read(p)["status"] for p in (folder / "history").glob("*.json")} == {"unmeasured", "pass"}
    assert verify(.5)["status"] == "pass"
    assert read(folder / "confirmation.json")["alpha"] == .5
    assert len(calls) == 3
    Path(on["path"]).write_bytes(b"replaced")
    with pytest.raises(ValueError, match="Held-out image differs"):
        verify(.75)


@pytest.mark.parametrize("legacy_export", [False, True])
def test_held_out_retry_keeps_native_gain_after_publication_interruption(regime, tmp_path, monkeypatch, legacy_export):
    from contextlib import contextmanager
    from lumen_studio.model_profiles import non_turbo

    profile = non_turbo()
    spec = dict(vibe="mage", search=[{"id": "search"}], confirmation=[{"id": "confirm"}], ranking=[])
    raw = {"sha256": "saved"}
    off, on = {"path": "off.png"}, {"path": "on.png"}
    monkeypatch.setattr(regime, "search_cases_for_run", lambda *args: {"search": {"off": off}})
    multipliers = iter((.5, 2.))

    def search(*args, **kwargs):
        multiplier = next(multipliers)
        return dict(alpha=multiplier, search=.5, trials=[(multiplier, .5)], damaged_strengths=[],
                    working=1, search_status="pass", rows={"search": {"on": on}})

    @contextmanager
    def load(*args):
        yield None

    gains = []
    verdicts = iter(("unmeasured", "pass"))

    def verify(root, group, scenes, runtime, raw, step, alpha, reader, pool, render):
        gains.append(alpha)
        return dict(status=next(verdicts))

    published = []

    def publish(*args):
        published.append(args[-1])
        if len(published) == 1:
            raise OSError("interrupted publication")
        return tmp_path / "slider.safetensors"

    monkeypatch.delenv("ANIMA_REGIME_MEASURE", raising=False)
    monkeypatch.setattr(regime, "search", search)
    monkeypatch.setattr(regime, "loaded", load)
    monkeypatch.setattr(regime, "verify_panel", verify)
    monkeypatch.setattr(regime, "export_slider", publish)
    out = SimpleNamespace(runtime=SimpleNamespace(sampling=profile))
    unit = 1 / profile.cfg

    def export(previous=None):
        return regime.export_searched(tmp_path, out, spec, {"raw": raw}, 7, {}, profile, 16, None, None,
                                      unit=unit, previous_export=previous)

    with pytest.raises(OSError, match="interrupted publication"):
        export()
    previous = None
    if legacy_export:
        # Older paused Mage exports have no gain reservation or search status field.
        reservation, = (tmp_path / "verification/7/selection").glob("*.json")
        reservation.unlink()
        previous = {key: value for key, value in published[0].items() if key != "search_status"}
    assert export(previous) == tmp_path / "slider.safetensors"
    assert gains == [.5 * unit, .5 * unit]
    assert published[0]["qualification"]["status"] == "unmeasured"
    assert published[1]["qualification"]["status"] == "passed"


@pytest.mark.parametrize("guided", [False, True])
def test_held_out_retry_keeps_selected_cases_after_render_interruption(regime, tmp_path, guided):
    from lumen_studio.model_profiles import TURBO, non_turbo

    profile = non_turbo() if guided else TURBO
    runtime = SimpleNamespace(identity={"model": profile.mode}, sampling=profile)
    atomic_json(tmp_path / "decision-provider.json", {"provider": "fixture"})
    off_path = tmp_path / "off.png"
    off_path.write_bytes(b"matched OFF")
    off = asdict(file_pin(off_path))
    scenes = [{"id": "case", "seed": 7, "neutral": "original caption"}]
    selected = {"case": {"prompt": "rewritten caption", "seed": 104736, "off": off}}
    other = {"case": dict(selected["case"], prompt="another caption", seed=7)}
    choices = iter((selected, other))
    rendered = []

    def render(cases, gain):
        rendered.append((cases, gain))
        if len(rendered) == 1:
            raise OSError("interrupted before rendering ON")
        return {"case": off}

    def panel(pool, cases, images, confirmation):
        return dict(status="pass", rows={"case": {"on": images["case"]}})

    reader = SimpleNamespace(questions={"effect": "fixture"}, panel=panel,
                             baseline_cases=lambda _: next(choices))
    gain = 1 / profile.cfg
    raw = {"sha256": "saved"}
    for status in ("unmeasured", "pass"):
        result = regime.verify_panel(tmp_path, "confirmation", scenes, runtime, raw, 7, gain,
                                     reader, None, render)
        assert result["status"] == status
    assert rendered == [(selected, gain), (selected, gain)]


def test_held_out_retry_recovers_legacy_partial_panel_without_remeasuring(regime, tmp_path):
    from lumen_studio.model_profiles import TURBO

    runtime = SimpleNamespace(identity={"model": "fixture"}, sampling=TURBO)
    provider = {"provider": "fixture"}
    atomic_json(tmp_path / "decision-provider.json", provider)
    reader = regime.SceneReader(None, {"effect": "fixture"})
    reader.baseline_cases = lambda _: pytest.fail("reselected the held-out OFF panel")
    scenes = [dict(id=name, framing="wide") for name in ("first", "second")]
    raw, alpha = {"sha256": "saved"}, .5
    off, rows = {}, {}
    for i, scene in enumerate(scenes):
        name = scene["id"]
        folder = tmp_path / name
        folder.mkdir()
        for file in ("image.png", "on.png"):
            (folder / file).write_bytes(f"{name}-{file}".encode())
        off[name] = asdict(file_pin(folder / "image.png"))
        request = dict(prompt=f"rewritten {name}", seed=104736 + i, runtime=runtime.identity,
                       sampler=TURBO.label, raw=None)
        atomic_json(folder / "render.json", dict(identity=request, image=off[name]))
        rows[name] = dict(on=asdict(file_pin(folder / "on.png")), original=.1, off_broken=0.,
                          baseline_structure="pass", candidate_structure="pass", quality=1.,
                          boss=.9 if i == 0 else None, case=1. if i == 0 else None)
    measured = dict(status="unmeasured", rows=rows, off=off)
    binding = regime.digest(dict(protocol="matched-panel-v1", group="confirmation", scenes=scenes,
                                 raw=raw["sha256"], runtime=runtime.identity, alpha=alpha,
                                 questions=reader.questions, provider=provider))
    path = tmp_path / "verification/7/confirmation.json"
    atomic_json(path, dict(raw=raw, alpha=alpha, binding=binding,
                           measurement_sha256=regime.digest(measured), **measured))
    calls = []

    def measure(before, after, baseline):
        calls.append(before)
        assert before == off["second"] and after == rows["second"]["on"]
        assert baseline == dict(effect=.1, broken=0., structure="pass")
        return dict(rows["second"], boss=.9, case=1.)

    reader.measure = measure
    with ThreadPoolExecutor(2) as pool:
        result = regime.verify_panel(tmp_path, "confirmation", scenes, runtime, raw, 7, alpha,
                                     reader, pool, lambda *args: pytest.fail("rendered a saved ON panel"))
    assert calls == [off["second"]]
    assert result["status"] == "pass" and result["rows"]["first"] == rows["first"]
    reservation = read(path.parent / "cases" / "confirmation" / f"{binding}.json")["cases"]
    assert reservation["second"]["prompt"] == "rewritten second" and reservation["second"]["seed"] == 104737


def test_prompt_provider_recovers_custom_transport_and_fenced_response(monkeypatch, tmp_path):
    from lumen_studio.study import scene_prompts as writer
    calls = []
    def chat(body):
        calls.append(True)
        if len(calls) == 1:
            raise RuntimeError("temporary transport error")
        payload = json.dumps(dict(scenes=[dict(id="x", neutral="An empty original interior")]))
        return dict(choices=[dict(message=dict(content="```json\n" + payload + "\n```"))])
    monkeypatch.setattr(writer.time, "sleep", lambda _: None)
    reply = writer.generate_batch(dict(model="fixture", instructions="write"), dict(
        idea="Soft evening light", split="search", scenes=[dict(id="x")]),
        lambda w, i: writer.request_batch(w, i, provider=SimpleNamespace(chat=chat)))
    assert len(calls) == 2 and reply["scenes"][0]["id"] == "x"


def test_prompt_writer_retries_a_repeated_baseline_with_feedback(monkeypatch):
    from lumen_studio.study import scene_prompts as writer

    inputs = dict(idea="mage", split="search", scenes=[dict(id="x")])
    repeated = "An adult in a greenhouse"
    fresh = "An empty tile workshop with an open side door"
    monkeypatch.setattr(writer.time, "sleep", lambda _: None)

    def ask(_, request):
        if request is inputs:
            return "fixture", dict(scenes=[dict(id="x", neutral=repeated)])
        assert "repeated a baseline" in request["validation_retry"]["rejection"]
        assert request["rejected_neutrals_to_avoid"] == [repeated]
        return "fixture", dict(scenes=[dict(id="x", neutral=fresh)])

    result = writer.generate_batch({}, inputs, ask, used={repeated.casefold()})
    assert result["scenes"] == [dict(id="x", neutral=fresh)]
    assert "validation_retry" not in inputs


def test_study_cli_authors_unlisted_phrase_and_honors_explicit_spec(monkeypatch, tmp_path):
    from lumen_studio.study import cli, scene_prompts
    phrase = "soft evening light"
    args = cli.arguments(["--vibe", phrase, "--model-dir", "model", "--out", str(tmp_path)])
    groups = {g: [dict(seed=i, neutral=g, treatments=[dict(positive="evening")])]
              for i, g in enumerate(("teaching", "search", "watched", "confirmation"))}
    def authored(root, vibe, *, sampling_profile=None, model_dir=None):
        assert model_dir == args.model_dir
        return groups

    monkeypatch.setattr(scene_prompts, "current_spec", authored)
    spec, name = cli.load_study_spec(args, tmp_path)
    assert name == phrase and spec["concepts"][name]["scene_phrase"]
    assert spec["validation"]["confirm"][0]["prompt"] == "confirmation"
    args.spec = tmp_path / "custom.json"
    atomic_json(args.spec, dict(concepts={}))
    with pytest.raises(ValueError, match="concept in --spec"):
        cli.load_study_spec(args, tmp_path)


def test_migrated_scene_cache_is_visible_to_distillation_and_legacy_cache_is_retained(regime, tmp_path):
    old = tmp_path / "targets"
    new = tmp_path / regime.VERSION / "targets"
    atomic_json(old / "index.json", {"method": "legacy"})
    atomic_json(new / "index.json", {"method": "whole-scene"})
    for _ in range(2):
        regime.expose_targets(tmp_path, new)
    assert read(old / "index.json") == {"method": "whole-scene"}
    archived, = (tmp_path / "previous-targets").iterdir()
    assert read(archived / "index.json") == {"method": "legacy"}


def test_search_keeps_legacy_receipts_and_continues_past_missing_readings(regime, tmp_path):
    calls = []
    def panel(pool, cases, alpha):
        calls.append(alpha)
        if alpha == 1.25:
            raise Unmeasured("probe did not finish")
        row = dict(baseline_structure="pass", candidate_structure="pass",
                   original=.1, boss=.1 + .8 / (1 + abs(alpha - 1.25)))
        return dict(status="pass", working=1, rows={case: row for case in cases})
    def run():
        return regime.search(tmp_path, lambda cases, alpha: alpha, None, SimpleNamespace(panel=panel),
                             448, {"sha256": "raw"}, {"scene": "source"})
    first = run()
    assert first["alpha"] is not None and dict(first["trials"])[1.25] is None
    assert 2.0 in calls
    folder, = (tmp_path / "search").iterdir()
    legacy = folder / "selection.json"
    atomic_json(legacy, {"selection": "historic"})
    calls.clear()
    assert run() == first and calls == [1.25]
    assert read(legacy) == {"selection": "historic"}


@pytest.mark.parametrize(("mode", "strength", "reason"), [
    ("damaged_high", .75, "Highest measured vibe gain"),
    ("intact_high", 1.25, "Highest measured vibe gain"),
    ("unavailable", 1 / 4.5, "could not be measured"),
    ("low_only", 1 / 4.5, "Highest measured vibe gain"),
    ("unknown_high", 1., "could not be measured"),
    ("all_damaged", 1 / 4.5, "Every tested strength"),
    ("no_gain", 1 / 4.5, "no positive vibe gain"),
])
def test_checkpoint_preview_search_is_bounded_and_advisory(regime, tmp_path, mode, strength, reason):
    from lumen_studio.model_profiles import non_turbo

    runtime = SimpleNamespace(sampling=non_turbo())
    scenes = [dict(id=f"watched-{seed}", neutral=f"scene {seed}", seed=seed) for seed in range(4)]
    renders = []
    measured = []

    def image(prompt, seed, *, raw=None, variation=None, gains=None):
        assert prompt == scenes[seed]["neutral"]
        alpha = gains[0] if gains else 0
        if gains:
            assert gains == [alpha] * runtime.sampling.steps and raw == "pinned-raw" and variation == "slider"
        renders.append((seed, alpha))
        path = tmp_path / f"{seed}_{alpha}"
        path.write_text(prompt)
        return file_pin(path)

    def read_image(ref):
        seed, alpha = Path(ref["path"]).name.split("_")
        seed, alpha = int(seed), float(alpha)
        measured.append((seed, alpha))
        if mode == "unavailable" or mode == "unknown_high" and alpha >= .75:
            raise OSError("judge unreachable")
        if (alpha and mode == "all_damaged" or mode == "low_only" and alpha >= .75
                or mode == "unknown_high" and alpha == 1 / 4.5
                or mode == "damaged_high" and alpha == 1.25 and seed == 0):
            return dict(effect=.99, structure="fail")
        value = {0: .20, 1 / 4.5: .4, .75: .75, 1.0: .60, 1.25: .80}[alpha] if mode != "no_gain" else .20
        return dict(effect=value, structure="pass")

    out = SimpleNamespace(runtime=runtime, image=image)
    with ThreadPoolExecutor(2) as pool:
        pairs = regime.checkpoint_preview(out, scenes, SimpleNamespace(sha256="pinned-raw"),
                                          "slider", None, pool, SimpleNamespace(single=read_image))
    assert {(seed, alpha) for seed, alpha in measured} == {
        (seed, alpha) for seed in (0, 1) for alpha in (0, 1 / 4.5, .75, 1, 1.25)
    }
    assert len(renders) == 14 and len(set(renders)) == 14
    assert [pair["case"] for pair in pairs] == [scene["id"] for scene in scenes]
    for pair in pairs:
        assert pair["strength"] == strength and reason in pair["reason"]
        assert Path(pair["off"]["path"]).name == f"{pair['seed']}_0"
        assert Path(pair["on"]["path"]).name == f"{pair['seed']}_{strength}"


def test_unavailable_non_turbo_preview_does_not_show_a_confirmed_broken_gain(regime, tmp_path):
    from lumen_studio.model_profiles import non_turbo
    scene = dict(id="studio", neutral="portrait", seed=19)
    def image(prompt, seed, *, gains=None, **kw):
        if gains and gains[0] < .5:
            raise OSError("low gain render interrupted")
        path = tmp_path / ("on" if gains else "off")
        path.write_bytes(path.name.encode())
        return file_pin(path)
    out = SimpleNamespace(runtime=SimpleNamespace(sampling=non_turbo()), image=image)
    def measure(row):
        return dict(structure="pass" if Path(row["path"]).name == "off" else "fail", effect=.1)
    with ThreadPoolExecutor(2) as pool:
        row, = regime.checkpoint_preview(out, [scene], SimpleNamespace(sha256="raw"), "mage", None,
                                         pool, SimpleNamespace(single=measure))
    assert row["off"] == row["on"] and row["strength"] == 0
    assert row["selection_status"] == "unmeasured" and "original" in row["reason"]


def test_repeated_judge_outage_does_not_use_new_teacher_round(regime, tmp_path, monkeypatch):
    monkeypatch.setattr(regime, "LIMIT", 1)
    scene = dict(id="desk", neutral="before", seed=7, framing="wide",
                 treatments=[dict(positive="after", explicit="cue")])
    spec = dict(vibe="lighting", teaching=[scene])
    image = tmp_path / "sample"
    image.write_bytes(b"image")
    renders = []
    def render(prompt, seed):
        renders.append((prompt, seed))
        return file_pin(image)
    out = SimpleNamespace(root=tmp_path, image=render)
    baseline = dict(structure="unmeasured", broken=None, effect=None)
    reader = SimpleNamespace(single=lambda _: baseline, measure=lambda *_: dict(
        original=.1, boss=.9, matched=.8, quality=1, case=.8, baseline_structure="pass", candidate_structure="pass"))
    with ThreadPoolExecutor(2) as pool:
        for _ in range(3):
            with pytest.raises(Unmeasured):
                regime.collect(out, spec, pool, reader, 1)
            assert renders == [("before", 7)]
            receipt = read(tmp_path / "teacher-rounds.json")
            assert [r["attempt"] for r in receipt["unmeasured_starts"]] == [0]
        baseline.update(structure="pass", broken=.05, effect=.1)
        result = regime.collect(out, spec, pool, reader, 1)
    assert len(renders) == 2 and read(tmp_path / "teacher-rounds.json") == result
    assert result["kept"]["desk"]["seed"] == 7


@pytest.mark.parametrize("count,working,passes", [(16, 1, False), (16, 7, False), (16, 8, True),
                                                  (5, 2, False), (5, 3, True), (1, 1, True)])
def test_held_out_coverage_is_stricter_than_search(regime, count, working, passes):
    cases = {i: dict(off=i, baseline={}) for i in range(count)}
    reader = regime.SceneReader(None, {})
    def measure(off, on, baseline):
        qualifies = off < working
        return dict(case=1. if qualifies else 0., quality=1., candidate_structure="pass",
                    boss=1. if qualifies else 0., original=0.)
    reader.measure = measure
    with ThreadPoolExecutor(2) as pool:
        assert reader.panel(pool, cases, cases)["status"] == "pass"
        result = reader.panel(pool, cases, cases, confirmation=True)
    assert (result["status"] == "pass") == passes
    assert result["working"] == working and result["required_working"] == (count + 1) // 2


def test_provider_sdk_errors_retry_and_fatal_http_status_propagates(monkeypatch, tmp_path):
    from lumen_studio.study import judge
    class SDKError(Exception):
        def __init__(self, status=None):
            self.response = SimpleNamespace(status_code=status)
    attempts = []
    responses = [SDKError(), SDKError(429), {"effect": .8}]
    def decide(*args):
        attempts.append(True)
        reply = responses.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply
    provider = SimpleNamespace(config={}, decide=decide)
    monkeypatch.setattr(judge.time, "sleep", lambda _: None)
    def ask(state):
        return judge.provider_decision(provider, tmp_path, "judge", [b"image"], state, {"effect": {}})
    assert ask("scene") == ask("scene") == {"effect": .8} and len(attempts) == 3
    responses.append(SDKError(403))
    with pytest.raises(SDKError):
        ask("another shot")
    assert len(attempts) == 4

def test_curve_lists_retained_steps_and_sheet_rejects_replaced_image(regime, tmp_path):
    from PIL import Image

    fit = tmp_path / "fit"
    for step in (112, 224, 336, 448):
        atomic_json(fit / f"{step}.json", {"raw": {"sha256": str(step)}})
    assert regime.retained_curve(fit, "224,112")[0] == (224, {"sha256": "224"})
    with pytest.raises(ValueError, match=r"112, 224, 336, 448"):
        regime.retained_curve(fit, "128,256")
    path = tmp_path / "preview.png"
    Image.new("RGB", (16, 16)).save(path)
    saved = asdict(file_pin(path))
    Image.new("RGB", (16, 16), "red").save(path)
    with pytest.raises(ValueError, match="measured SHA256"):
        regime.contact_sheet([(saved, saved)], tmp_path / "sheet.jpg")


def test_partial_round_with_one_ambiguous_image_can_continue_after_resume(regime, tmp_path, monkeypatch):
    monkeypatch.setattr(regime, "LIMIT", 1)
    spec = dict(vibe="Evening", teaching=[dict(id="desk", neutral="off", seed=7, framing="wide",
                treatments=[dict(positive=p, explicit=p) for p in ("uncertain", "measured")])])
    def render(prompt, seed):
        path = tmp_path / f"{prompt}-{seed}"
        path.write_text(prompt)
        return file_pin(path)
    calls = []
    def measure(off, on, baseline):
        name = Path(on["path"]).name
        calls.append(name)
        after = .85 if name.endswith("-104736") else .3
        return dict(original=.1, boss=after, matched=.8, quality=.9,
                    case=None if name == "uncertain-7" else .4,
                    baseline_structure="pass", candidate_structure="pass")
    out = SimpleNamespace(root=tmp_path, image=render)
    reader = SimpleNamespace(single=lambda _: dict(structure="pass", effect=.1, broken=.02), measure=measure)
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(RuntimeError, match="after 1 teacher rounds"):
            regime.collect(out, spec, pool, reader, 1)
        result = regime.collect(out, spec, pool, reader, 2)
    assert result["kept"]["desk"]["seed"] == 104736
    assert calls.count("uncertain-7") == 2 and calls.count("measured-7") == 1


def test_baseline_seed_cap_can_extend_the_same_off_only_sequence(regime, tmp_path, monkeypatch):
    scene = dict(id="coast", seed=44, neutral="coastal village", framing="wide")
    rendered = []
    def image(prompt, seed):
        assert prompt == scene["neutral"]
        rendered.append(seed)
        path = tmp_path / str(seed)
        path.write_text("fixture")
        return file_pin(path)
    reader = regime.SceneReader(SimpleNamespace(image=image), {})
    seeds = [scene["seed"] + i * 104729 for i in range(6)]
    reader.single = lambda off: dict(effect=.1 if Path(off["path"]).name == str(seeds[4]) else .6,
                                     broken=.05, structure="pass")
    monkeypatch.delenv("ANIMA_REGIME_BASELINE_SEEDS", raising=False)
    with pytest.raises(RuntimeError, match="in 4 seeds"):
        reader.baseline_cases([scene])
    monkeypatch.setenv("ANIMA_REGIME_BASELINE_SEEDS", "6")
    selected = reader.baseline_cases([scene])
    assert rendered == seeds[:4] + seeds[:5] and selected["coast"]["seed"] == seeds[4]


def test_rejected_off_prompt_is_replaced_and_the_rewrite_is_reused(regime, tmp_path, monkeypatch):
    from lumen_studio.study import scene_prompts

    scene = dict(id="search-01", seed=44, neutral="lanterns above a stone altar", framing="wide")
    spec = dict(vibe="magic", search=[scene])
    neutral = "ordinary bicycles parked outside a grocery store in daylight"
    requests = []

    def ask(writer, request, *, provider):
        requests.append(request)
        [template] = request["response_schema"]["scenes"]
        assert isinstance(template["neutral"], str)
        return writer["model"], {"scenes": [dict(template, neutral=neutral)]}

    rendered = []

    def image(prompt, seed):
        rendered.append((prompt, seed))
        path = tmp_path / ("replacement" if prompt == neutral else "original")
        path.write_text(prompt)
        return file_pin(path)

    monkeypatch.setattr(scene_prompts, "request_batch", ask)
    monkeypatch.setenv("ANIMA_REGIME_BASELINE_SEEDS", "2")
    monkeypatch.setenv("ANIMA_REGIME_BASELINE_REWRITES", "1")
    reader = regime.SceneReader(SimpleNamespace(image=image), {}, rewrite_off=lambda s, rejected:
                                scene_prompts.rewrite_baseline(tmp_path, spec, s, rejected))
    reader.single = lambda off: dict(effect=.1 if Path(off["path"]).name == "replacement" else .6,
                                     broken=.05, structure="pass")
    first = reader.baseline_cases([scene])
    assert reader.baseline_cases([scene]) == first
    assert first[scene["id"]]["prompt"] == neutral
    assert rendered == [(scene["neutral"], 44), (scene["neutral"], 44 + 104729), (neutral, 44)] * 2
    assert len(requests) == 1
    assert requests[0]["rejected_off_captions"] == [scene["neutral"]]
    assert requests[0]["scenes"] == [{"id": scene["id"], "framing": "wide"}]

    reader.single = lambda _: dict(effect=None, broken=.05, structure="unmeasured")
    rendered.clear()
    with pytest.raises(RuntimeError, match="Unmeasured OFF baseline"):
        reader.baseline_cases([scene])
    assert rendered == [(scene["neutral"], 44)] and len(requests) == 1


def test_completed_ambiguous_integrity_is_rejected_while_missing_reading_is_retryable(regime, tmp_path):
    from PIL import Image
    path = tmp_path / "neutral.png"
    Image.new("RGB", (32, 32), "white").save(path)
    record = file_pin(path)
    integrity = dict(status="unmeasured", checks={"broken_structure": .55})
    outputs = SimpleNamespace(
        image=lambda *_: record, integrity=SimpleNamespace(check=lambda _: integrity),
        drawing=SimpleNamespace(broken=lambda _: .03),
        judge=SimpleNamespace(_decide=lambda images, state, questions: dict.fromkeys(questions, .1)))
    reader = regime.SceneReader(outputs, regime.questions.build("Soft evening light"))
    scene = dict(id="coast", neutral="village", seed=1, framing="wide")
    assert reader.single(asdict(record))["structure"] == "ambiguous"
    with pytest.raises(RuntimeError, match="in 4 seeds"):
        reader.baseline_cases([scene])
    cases = {"coast": dict(off=asdict(record), baseline=dict(effect=.1, broken=.03, structure="pass"))}
    with ThreadPoolExecutor(1) as pool:
        assert reader.panel(pool, cases, {"coast": asdict(record)}, confirmation=True)["status"] == "unmeasured"
    integrity["checks"]["broken_structure"] = None
    assert reader.single(asdict(record))["structure"] == "unmeasured"
    with pytest.raises(RuntimeError, match="Unmeasured OFF"):
        reader.baseline_cases([scene])


def test_watched_pair_calibration_requires_changed_intact_and_both_fault_fixtures(regime, tmp_path, monkeypatch):
    reader = regime.FrameIntegrity(tmp_path, scene=True)
    seen = []
    def check(off, on):
        seen.append((off.sha256, on.sha256))
        return dict(status="fail" if off.sha256 != on.sha256 else "pass")
    monkeypatch.setattr(reader, "watched_pair", check)
    proof = reader.calibrate_watched_pair()
    assert len(seen) == 4 and len({on for _, on in seen}) == 4
    assert not proof["passed"] and proof["cases"]["coherent-dim"]["expected"] == "pass"


def test_guided_targets_teach_the_edit_at_the_size_the_sampler_draws():
    from lumen_studio.study.boss_targets import field_context, target_field, SCENE_METHOD
    runtime = SimpleNamespace(device="cpu", encode=lambda prompt: 4.,
                              predict=lambda latent, timestep, embedding: torch.full_like(latent, embedding))
    row = dict(selection={k: dict(output=dict(sha256=k)) for k in ("positive", "neutral")})
    rows = {"positive": dict(neutral_sha256="neutral", explicit="evening")}
    before, after = torch.full((2, 2), 2.), torch.tensor([[2.5, 3.], [3.5, 4.]])
    record = dict(position=3, timestep=3, latent=before)
    raw = target_field(runtime, record, before, after, field_context(runtime, dict(method=SCENE_METHOD, rows=rows), None, row, (2, 2)))
    guided = target_field(runtime, record, before, after,
                          field_context(runtime, dict(method=SCENE_METHOD, rows=rows, edit_scale=4.5), None, row, (2, 2)))
    torch.testing.assert_close(guided - before, (raw - before) * 4.5)


def test_search_keeps_uncertain_structure_and_marks_damage_down(regime, tmp_path):
    def panel(pool, cases, alpha):
        # Stronger settings read as more of the idea. From 1.5 the drawing degrades, and it breaks at 3.
        structure = "fail" if alpha >= 3 else "ambiguous" if alpha >= .75 else "pass"
        row = dict(baseline_structure="pass", candidate_structure=structure, original=.1,
                   boss=.1 + min(alpha, 2) * .3, quality=max(0., 1 - max(0, alpha - 1.5) * 2))
        return dict(status="unmeasured", working=0, rows={case: row for case in cases})
    found = regime.search(tmp_path, lambda cases, alpha: alpha, None, SimpleNamespace(panel=panel), 448,
                          {"sha256": "weights"}, {"case": "OFF"})
    trials = dict(found["trials"])
    assert found["alpha"] == pytest.approx(1.5, abs=1 / 16)
    assert trials[1.0] == pytest.approx(.3) and trials[2.0] == pytest.approx(0)
    assert all(score is None for alpha, score in trials.items() if alpha >= 3)


def test_character_scenes_teach_wardrobe_pairs_and_measure_held_out_people(tmp_path, monkeypatch):
    from lumen_studio.study import scene_prompts
    from lumen_studio.model_profiles import non_turbo
    monkeypatch.setenv("ANIMA_REGIME_SCENES", "character")
    spec = scene_prompts.current_spec(tmp_path, "mage", sampling_profile=non_turbo())
    assert [len(spec[group]) for group in scene_prompts.GROUPS] == [24, 4, 4, 4, 8]
    names = [scene["id"] for group in scene_prompts.GROUPS for scene in spec[group]]
    assert len(set(names)) == len(names)
    pair = spec["teaching"][0]
    assert "dressed from head to toe as a mage" in pair["treatments"][1]["positive"]
    assert pair["neutral"].split("wearing")[0] == pair["treatments"][1]["positive"].split("dressed")[0]
    # A resumed run keeps its scenes without the switch.
    monkeypatch.delenv("ANIMA_REGIME_SCENES")
    assert scene_prompts.current_spec(tmp_path, "mage", sampling_profile=non_turbo()) == spec


def test_search_replays_every_interruption_and_recovers_missing_judgments(regime, tmp_path):
    cases = {"scene": {"seed": 1}}
    def run(root, calls, *, stop=None, outage=False):
        def panel(pool, selected, alpha):
            if len(calls) == stop:
                raise KeyboardInterrupt
            calls.append(alpha)
            if outage:
                raise OSError("judge unavailable")
            # A separate optimum at the mandatory overdrive probe is invisible
            # to a local walk around the first observation.
            value = 1 if alpha == 2 else .6 / (1 + abs(1 - alpha))
            row = dict(baseline_structure="pass", candidate_structure="fail" if alpha > 2 else "pass",
                       original=0, boss=value, quality=1)
            return dict(working=1, rows={"scene": row})
        return regime.search(root, lambda selected, alpha: alpha, None, SimpleNamespace(panel=panel),
                             48, {"sha256": "raw"}, cases)

    calls = []
    expected = run(tmp_path / "whole", calls)
    assert expected["alpha"] == 2 and expected["damaged_strengths"]
    for boundary in range(len(calls)):
        root = tmp_path / str(boundary)
        before, after = [], []
        with pytest.raises(KeyboardInterrupt):
            run(root, before, stop=boundary)
        assert run(root, after) == expected
        assert before + after == calls
    down = tmp_path / "outage"
    missing = []
    assert run(down, missing, outage=True)["alpha"] is None
    healthy = []
    recovered = run(down, healthy)
    assert recovered["alpha"] == expected["alpha"]
    assert set(missing) <= set(healthy) and len(set(healthy)) == len(healthy)
    assert list(down.glob("search/*/history/0x*.json"))
    assert all(dict(recovered["trials"])[alpha] is None for alpha in recovered["damaged_strengths"])
    again = []
    assert run(down, again) == recovered and not again


def test_export_recovers_interrupted_publish_and_repairs_older_receipts(regime, tmp_path, monkeypatch):
    import slider_export
    raw = tmp_path / "RAW.safetensors"

    def publish(step):
        raw.write_text(str(step))
        pin = asdict(file_pin(raw))
        for suffix, key in ((".engine.json", "sha256"), (".scoped.json", "native_RAW_sha256")):
            atomic_json(raw.with_suffix(suffix), {key: pin["sha256"], "completed_steps": step})
        return regime.export_slider(tmp_path, "mage", pin, .5, step, lambda p: p.write_text(str(step)),
                                    dict(updates=step, raw=pin, trials=[(.5, 1)],
                                         samples={"sheet": str(tmp_path / "slider/samples.jpg")}))

    stable = publish(48)
    archived = stable.parent.resolve()
    legacy = read(archived / "result.json")
    legacy.update(slider=str(stable), samples={"sheet": str(tmp_path / "slider/samples.jpg")})
    atomic_json(archived / "result.json", legacy)
    old = tmp_path / "result-48.json"
    atomic_json(old, legacy)
    with monkeypatch.context() as patch:
        def interrupt(*args):
            raise KeyboardInterrupt
        patch.setattr(slider_export, "publish_link", interrupt)
        with pytest.raises(KeyboardInterrupt):
            publish(96)
    assert stable.read_text() == "48" and read(tmp_path / "result.json") == legacy
    assert (slider_export.pending_generation(tmp_path) / "mage.safetensors").read_text() == "96"
    slider_export.recover_publication(tmp_path)
    assert slider_export.pending_generation(tmp_path) is None
    assert stable.read_text() == "96" and Path(read(old)["slider"]).read_text() == "48"
    assert Path(read(old)["samples"]["sheet"]).read_text() == "48"
    publish(96)
    assert len(list((tmp_path / "slider-generations").iterdir())) == 2
    assert read(archived / "result.json") == legacy


def test_preview_resolves_committed_raw_before_observation_and_requires_a_selected_arm(regime, tmp_path):
    from retained import checkpoint
    from preview import preview_cases
    rates = dict(g=.01, d=.02, particle=.03)
    arm = training.arm_path(tmp_path, rates)
    record = dict(step=48, raw={"sha256": "a"})
    atomic_json(arm / "updates/000048.json", record)
    assert checkpoint(tmp_path, tmp_path, 48) == record
    atomic_json(tmp_path / "spec.json", {"watched": [{"id": "x", "neutral": "day", "seed": 1}], "search": []})
    assert preview_cases(tmp_path, record) == {"x": dict(prompt="day", seed=1, off=None)}
    atomic_json(tmp_path / "rates/other/fit/48.json", dict(step=48, raw={"sha256": "b"}))
    with pytest.raises(ValueError, match="Multiple rate arms"):
        checkpoint(tmp_path, tmp_path, 48)
    atomic_json(tmp_path / "regime-rates-48.json", {"rates": rates})
    assert checkpoint(tmp_path, tmp_path, 48) == record
    atomic_json(arm / "failure.json", {"status": "fail"})
    with pytest.raises(training.Catastrophe):
        checkpoint(tmp_path, tmp_path, 48, for_selection=True)
    assert checkpoint(tmp_path, tmp_path, 48) == record
    atomic_json(tmp_path / "result-48.json", {"rates": rates, "raw": {"sha256": "swapped"}})
    with pytest.raises(ValueError, match="differs"):
        checkpoint(tmp_path, tmp_path, 48)


def test_interruption_after_failed_panel_cannot_reopen_training_or_promote(tmp_path):
    rates = dict(g=.01, d=.02, particle=.03)
    arm = training.arm_path(tmp_path, rates)
    raw = tmp_path / "raw"
    raw.write_bytes(b"RAW")
    pin = asdict(file_pin(raw))
    failed = dict(raw=pin, status="fail")
    atomic_json(arm / "fit/48.json", failed)
    for budget in (48, 112):
        with pytest.raises(training.Catastrophe):
            training.train(SimpleNamespace(root=tmp_path, runtime=None), None, {}, rates, budget, "fit",
                           preview=lambda *args: pytest.fail("used quarantined arm"))
    assert read(arm / "failure.json") == dict(step=48, phase="fit", result=failed)


@pytest.mark.parametrize("legacy_record", [False, True])
@pytest.mark.parametrize("needs_new_seed", [False, True])
def test_mixed_start_batch_retries_only_the_unanswered_saved_image(regime, tmp_path, monkeypatch, legacy_record,
                                                                   needs_new_seed):
    monkeypatch.setattr(regime, "LIMIT", 2)
    spec = dict(vibe="fixture", teaching=[
        dict(id=name, neutral=name, seed=i, framing="wide", treatments=[dict(positive=f"{name} on")])
        for i, name in enumerate(("lamp", "desk"))
    ])
    renders, reads = [], []
    def render(prompt, seed):
        renders.append((prompt, seed))
        path = tmp_path / prompt
        path.write_text(prompt)
        return file_pin(path)
    def baseline(ref):
        name = Path(ref["path"]).name
        reads.append(name)
        unanswered = name == "desk" and reads.count(name) <= (2 if needs_new_seed else 1)
        return dict(effect=None if unanswered else .1, structure="pass", broken=.05)
    reader = SimpleNamespace(single=baseline, measure=lambda *_: dict(
        original=.1, boss=.9, matched=.8, quality=1, case=.8, baseline_structure="pass", candidate_structure="pass"))
    out = SimpleNamespace(root=tmp_path, image=render)
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(RuntimeError, match="after 1 teacher rounds"):
            regime.collect(out, spec, pool, reader, 1)
        progress = tmp_path / "teacher-rounds.json"
        saved = read(progress)
        assert [row["scene"] for row in saved["unmeasured_starts"]] == ["desk"]
        if legacy_record:
            saved["record"].extend(saved["unmeasured_starts"])
            saved["unmeasured_starts"] = []
            atomic_json(progress, saved)
        result = regime.collect(out, spec, pool, reader, 2 if needs_new_seed else 1)
    assert list(result["kept"]) == ["lamp", "desk"]
    if needs_new_seed:
        assert [row["seed"] for row in result["unmeasured_starts"]] == [1]
        assert reads == ["lamp", "desk", "desk", "desk"]
        assert renders == [("lamp", 0), ("desk", 1), ("desk", 104730), ("lamp on", 0), ("desk on", 104730)]
    else:
        assert result["unmeasured_starts"] == []
        assert reads == ["lamp", "desk", "desk"]
        assert renders == [("lamp", 0), ("desk", 1), ("lamp on", 0), ("desk on", 1)]


@pytest.mark.parametrize("outage", [False, True])
def test_recovered_treatments_count_once_toward_cutoff(regime, tmp_path, monkeypatch, outage):
    monkeypatch.setattr(regime, "LIMIT", 2)
    monkeypatch.setattr(regime, "next_scenes", lambda *_: pytest.fail("Saved measured teachers fill both slots"))
    spec = dict(vibe="fixture", teaching=[
        dict(id=name, neutral=name, seed=i, framing="wide", treatments=[dict(positive=f"{name} on")])
        for i, name in enumerate(("lamp", "desk"))
    ])
    renders = []
    def render(prompt, seed):
        renders.append(prompt)
        path = tmp_path / prompt
        path.write_text(prompt)
        return file_pin(path)
    def measure(*_):
        return dict(original=.1, boss=.72, matched=.9, quality=1., case=None if outage else .6,
                    baseline_structure="pass", candidate_structure="pass")
    out = SimpleNamespace(root=tmp_path, image=render)
    reader = SimpleNamespace(single=lambda _: dict(effect=.1, structure="pass", broken=.05), measure=measure)
    with ThreadPoolExecutor(1) as pool:
        if outage:
            with pytest.raises(Unmeasured):
                regime.collect(out, spec, pool, reader, batch_size=2)
            assert read(tmp_path / "teacher-rounds.json")["admission"]["attempts"] == 0
            outage = False
        result = regime.collect(out, spec, pool, reader, batch_size=2)
        assert regime.collect(out, spec, pool, reader, batch_size=2) == result
    assert list(result["kept"]) == ["lamp", "desk"]
    assert result["admission"] == dict(batch_size=2, attempts=0, admitted=0, minimum_score=70,
                                       changes=[dict(after=2, previous=75, current=70)])
    assert len(result["record"]) == 2
    assert renders == ["lamp", "desk", "lamp on", "desk on"]


@pytest.mark.parametrize("step,accepted", [(113, 515), (144, 512), (144, 511)])
def test_regime_qualifies_only_a_completed_worker_goal(regime, tmp_path, monkeypatch, step, accepted):
    """Exercise the real rate choice, strength reservation and versioned publication."""
    monkeypatch.setenv("ANIMA_EXPORT_POLICY", "raw")  # Archival byte-only checkpoints in this fixture.
    from contextlib import nullcontext
    import hashlib
    from lumen_studio.contracts import digest
    from lumen_studio.model_profiles import TURBO

    monkeypatch.setenv("ANIMA_FEDERATION_DIR", str(tmp_path / "control"))
    monkeypatch.setenv("ANIMA_FEDERATION_GOAL", "quality-first-v1")
    monkeypatch.setenv("ANIMA_FEDERATION_WORKERS", "7")
    monkeypatch.setenv("ANIMA_REGIME_ALPHA_SEARCH", "1")
    monkeypatch.setenv("ANIMA_REGIME_MEASURE", "1")
    monkeypatch.delenv("ANIMA_REGIME_UPDATES", raising=False)
    model = {"model": "fixture"}
    runtime = SimpleNamespace(close=lambda: None, identity=model, sampling=TURBO)
    monkeypatch.setattr("lumen_studio.model_profiles.model_profile", lambda _: TURBO)
    monkeypatch.setattr("lumen_studio.provenance.model_identity", lambda _: model)
    monkeypatch.setattr(regime, "open_runtime", lambda **k: runtime)
    monkeypatch.setattr(regime, "add_boss_scenes", lambda *a, **k: object())
    atomic_json(tmp_path / "spec.json", dict(vibe="Happy", watched=[], search=[], confirmation=[], ranking=[]))
    atomic_json(tmp_path / "teachers.json", dict(kept={}))
    weights = tmp_path / f"RAW{step:06d}.safetensors"

    def train(out, cache, panels, rates, updates, phase, *, federation, schedule_horizon, **kwargs):
        assert updates == 144 and schedule_horizon == 1024 and federation.max_workers == 7
        weights.write_bytes(f"step {step}".encode())
        raw = asdict(file_pin(weights))
        for ext, key in ((".engine.json", "sha256"), (".scoped.json", "native_RAW_sha256")):
            atomic_json(weights.with_suffix(ext), {key: raw["sha256"], "completed_steps": step})
        counters = dict(master_step=step, accepted_syncs=accepted, worker_steps=accepted, rejected_syncs=0)
        checkpoint = dict(contract=hashlib.sha256(b"fixture").hexdigest(), **counters)
        checkpoint["checksum"] = digest(checkpoint)
        status = dict(target_steps=updates, effective_steps=step + accepted, **counters)
        record = dict(contract="fixture", checkpoint=checkpoint, status=status, goal=asdict(federation.goal),
                      stop_reason=federation.goal.stop_reason(status))
        return dict(step=step, raw=raw, federated=record)

    checked = []
    def verify(root, group, scenes, rt, raw, updates, *args):
        checked.append((group, updates))
        return dict(status="pass")

    monkeypatch.setattr(regime, "train", train)
    monkeypatch.setattr(regime, "loaded", lambda *a: nullcontext())
    monkeypatch.setattr(regime, "search_cases_for_run", lambda *a: {})
    monkeypatch.setattr(regime, "search", lambda *a, **k: dict(
        alpha=1., search=.9, working=1, search_status="pass", rows={}, trials=[], damaged_strengths=[]))
    monkeypatch.setattr(regime, "verify_panel", verify)
    monkeypatch.setattr(regime, "contact_sheet", lambda images, path: path.write_bytes(b"fixture"))
    if accepted < 512:
        with pytest.raises(RuntimeError, match="Insufficient worker participation"):
            regime.run(tmp_path, "Happy", panels={})
        assert weights.is_file() and not checked
        assert not any((tmp_path / name).exists() for name in ("verification", "slider", "result.json"))
        return

    # A retry after delivery must keep the same checkpoint and rate choice.
    for _ in range(2):
        regime.run(tmp_path, "Happy", panels={})
        assert checked == [("confirmation", step), ("ranking", step)]
        checked.clear()
        result = read(tmp_path / "result.json")
        assert result["updates"] == result["step"] == read(tmp_path / "slider/use.json")["updates"] == step
        assert result == read(tmp_path / f"result-{step}.json")
        assert result["qualification"]["status"] == "passed"
        assert (tmp_path / "verification" / str(step) / "selection").is_dir()
        for n in {step, 144}:
            assert read(tmp_path / f"regime-rates-{n}.json") == dict(updates=n, rates=result["rates"], horizon=1024)
    if step < 144:
        assert not (tmp_path / "result-144.json").exists()
        atomic_json(tmp_path / f"regime-rates-{step}.json", dict(updates=step, rates=result["rates"], horizon=512))
        with pytest.raises(ValueError, match="rates or schedule"):
            regime.run(tmp_path, "Happy", panels={})
        assert not checked and read(tmp_path / "result.json") == result


def test_regime_rejects_wrong_goal_budget_before_training(regime, tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMA_FEDERATION_DIR", str(tmp_path / "control"))
    monkeypatch.setenv("ANIMA_FEDERATION_GOAL", "quality-first-v1")
    monkeypatch.setenv("ANIMA_REGIME_UPDATES", "448")
    with pytest.raises(ValueError, match="master budget of 144"):
        regime.run(tmp_path, "Happy")
    assert list(tmp_path.iterdir()) == []


def test_direct_fit_uses_the_supervisors_federation_settings(regime, tmp_path, monkeypatch):
    directory = tmp_path / "control"
    monkeypatch.setenv("ANIMA_FEDERATION_DIR", str(directory))
    monkeypatch.setenv("ANIMA_FEDERATION_WORKERS", "1")
    monkeypatch.delenv("ANIMA_FEDERATION_GOAL", raising=False)

    def train(*args, federation, **kwargs):
        assert federation.directory == directory and federation.max_workers == 1 and federation.goal is None
        return {"step": 7}

    monkeypatch.setattr(regime, "train", train)
    _, result = regime.fit(SimpleNamespace(root=tmp_path), None, [], {}, 7, 1024, None, None)
    assert result == {"step": 7}

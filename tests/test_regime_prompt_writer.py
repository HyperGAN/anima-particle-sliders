import json
from pathlib import Path

import pytest


@pytest.fixture
def writer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "research/vibe-regime"))
    import prompt_writer
    monkeypatch.setattr(prompt_writer.time, "sleep", lambda _: None)
    return prompt_writer


def completion(settings, inputs):
    rows = [
        dict(id=a["id"], neutral=f"an empty vessel at {a['id']}",
             treatments=[dict(positive=f"{a['id']} concept {n}", explicit=f"{a['id']} stronger {n}")
                         for n in range(3)])
        for a in reversed(inputs["scenes"])
    ]
    return "served-model", dict(scenes=rows)


def test_writes_all_prompts_and_continues_from_last_good_batch(writer, tmp_path, monkeypatch):
    from lumen_studio.study import scene_prompts

    phrase = "an impossible tide"
    calls = []

    def interrupted(settings, inputs):
        assert settings["target"] == "Anima Turbo v1.1"
        assert settings["model"] == "first-model"
        assert inputs["idea"] == phrase
        assert all(set(anchor) == {"id", "framing"} for anchor in inputs["scenes"])
        calls.append(inputs["scenes"][0]["id"])
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return completion(settings, inputs)

    monkeypatch.setenv("ANIMA_PROMPT_MODEL", "first-model")
    with pytest.raises(RuntimeError, match="interrupted"):
        writer.load_spec(tmp_path, phrase, ask=interrupted)
    assert not (tmp_path / "spec.json").exists()
    progress = json.loads((tmp_path / "prompt-rewrites/progress.json").read_bytes())
    assert len(progress["teaching"]) == writer.BATCH_SIZE
    monkeypatch.setenv("ANIMA_PROMPT_MODEL", "changed-between-runs")
    monkeypatch.setattr(scene_prompts, "BRIEF", "New brief for fresh runs only.")
    def resume(settings, inputs):
        assert settings["model"] == "first-model"
        assert "New brief for fresh runs only." not in settings["instructions"]
        assert inputs["scenes"][0]["id"] != calls[0]
        return completion(settings, inputs)

    grid = writer.load_spec(tmp_path, phrase, ask=resume)
    assert grid["prompt_writer"]["served_models"] == ["served-model"]
    assert len(grid["teaching"]) == 24 and len(grid["confirmation"]) == 16
    for s in grid["teaching"]:
        assert all(set(t) == {"positive"} for t in s["treatments"])
        assert s["neutral"] == f"an empty vessel at {s['id']}"
        assert [t["positive"] for t in s["treatments"]] == [f"{s['id']} concept {n}" for n in range(3)]
    copied = tmp_path / "continued-job"
    copied.mkdir()
    (copied / "spec.json").write_bytes((tmp_path / "spec.json").read_bytes())
    assert writer.load_spec(copied, phrase, ask=lambda *_: pytest.fail("rewrote saved text")) == grid
    with pytest.raises(ValueError, match="phrase changed"):
        writer.load_spec(copied, "different", ask=completion)
    grid["teaching"][0]["neutral"] = "unrelated edit"
    (copied / "spec.json").write_text(json.dumps(grid))
    with pytest.raises(ValueError, match="specification"):
        writer.load_spec(copied, phrase, ask=completion)


@pytest.mark.parametrize("count", [12, 36])
def test_custom_scene_count_preserves_held_out_panels_on_resume(writer, tmp_path, count):
    phrase = "an impossible tide"
    default = writer.library.scene_grid(phrase)
    grid = writer.load_spec(tmp_path, phrase, ask=completion, teaching_scenes=count)
    assert len(grid["teaching"]) == count
    assert len({row["seed"] for group in writer.GROUPS for row in grid[group]}) == count + 32
    for group in writer.GROUPS[1:]:
        assert [(row["id"], row["seed"], row["framing"]) for row in grid[group]] == [
            (row["id"], row["seed"], row["framing"]) for row in default[group]]
    assert writer.load_spec(tmp_path, phrase, ask=lambda *_: pytest.fail("rewrote saved prompts")) == grid
    with pytest.raises(ValueError, match="scene count changed"):
        writer.load_spec(tmp_path, phrase, teaching_scenes=24)


def test_bad_rewrites_retry_and_never_fall_back_to_image_templates(writer, tmp_path):
    calls = []
    def malformed(settings, inputs):
        calls.append(inputs)
        model, reply = completion(settings, inputs)
        edits = reply["scenes"][0]["treatments"]
        edits[1]["positive"] = edits[0]["positive"]
        return model, reply
    with pytest.raises(RuntimeError, match="repeated a render prompt"):
        writer.load_spec(tmp_path, "shattered sky", ask=malformed)
    assert len(calls) == 3 and not (tmp_path / "spec.json").exists()


def test_character_framings_and_neutral_guidance_are_used_in_both_sampling_modes(writer):
    from lumen_studio.model_profiles import TURBO, non_turbo
    from lumen_studio.study.scene_questions import build

    latest = writer.library.scene_grid("example role")
    previous = writer.library.scene_grid("example role", version=writer.library.SCENE_WRITER_V2)
    assert any("side-profile" in row["framing"] for row in latest["teaching"])
    for group in writer.GROUPS:
        assert all("portrait" in row["framing"] for row in latest[group])
        assert [(row["id"], row["seed"]) for row in latest[group]] == [
            (row["id"], row["seed"]) for row in previous[group]]
    turbo = writer.writer_target(TURBO)
    regular = writer.writer_target(non_turbo())
    assert writer.NEUTRAL_GUIDANCE in turbo["instructions"]
    assert writer.NEUTRAL_GUIDANCE in regular["neutral_instructions"]
    for settings in (turbo, regular):
        assert "replace the ordinary outfit" in settings["instructions"]
    assert build("example role") == build("example role", version=writer.library.SCENE_WRITER_V2)


def test_non_turbo_freezes_clean_neutrals_before_requesting_treatments(writer, tmp_path):
    from lumen_studio.model_profiles import non_turbo

    calls = []

    def ask(settings, inputs):
        split = inputs["split"]
        calls.append(split)
        if split == "teaching":
            assert settings["instructions"] == writer.NON_TURBO_TREATMENTS
            anchor, = inputs["scenes"]
            assert anchor["neutral"] == "A commuter walking past a bakery"
            if calls.count(split) == 1:
                raise RuntimeError("interrupted before treatments")
            return "treatment model", {"scenes": [{
                "id": anchor["id"], "neutral": "A mage already casting a spell",
                "treatments": [{"positive": f"mage treatment {n}"} for n in range(3)],
            }]}

        assert settings["instructions"] == writer.NON_TURBO_NEUTRALS
        if split == "teaching_neutral":
            # Reject the first neutral before it reaches the treatment writer.
            caption = "An ordinary mage walking past a bakery" if len(calls) == 1 else "A commuter walking past a bakery"
            if len(calls) == 2:
                assert "explicitly names" in inputs["validation_retry"]["rejection"]
            return "neutral model", {"scenes": [{"id": inputs["scenes"][0]["id"], "neutral": caption}]}
        return completion(settings, inputs)

    with pytest.raises(RuntimeError, match="interrupted before treatments"):
        writer.load_spec(tmp_path, "mage", ask=ask, sampling_profile=non_turbo(), teaching_scenes=1)

    spec = writer.load_spec(tmp_path, "mage", ask=ask, sampling_profile=non_turbo(), teaching_scenes=1)
    assert calls.count("teaching_neutral") == 2
    assert spec["teaching"][0]["neutral"] == "A commuter walking past a bakery"
    assert spec["prompt_writer"]["served_models"] == ["neutral model", "treatment model", "served-model"]
    assert writer.load_spec(tmp_path, "mage", ask=lambda *_: pytest.fail("rewrote frozen prompts")) == spec


def test_v2_partial_writer_plan_resumes_with_its_original_grid(writer, tmp_path):
    version = writer.library.SCENE_WRITER_V2
    folder = tmp_path / "prompt-rewrites"
    folder.mkdir()
    vibe = "example role"
    settings = {"model": "old writer", "instructions": "The user message has the anchors."}
    (folder / "writer.json").write_text(json.dumps({"phrase": vibe, "phrase_version": version, "writer": settings}))
    calls = []

    def interrupt(settings, inputs):
        calls.append(inputs["scenes"][0]["id"])
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return completion(settings, inputs)

    with pytest.raises(RuntimeError, match="interrupted"):
        writer.load_spec(tmp_path, vibe, ask=interrupt)

    first = calls[0]

    def resume(settings, inputs):
        assert inputs["scenes"][0]["id"] != first
        return completion(settings, inputs)

    saved = writer.load_spec(tmp_path, vibe, ask=resume)
    assert saved["phrase_version"] == version and saved["teaching"][0]["framing"] == "wide establishing shot"
    assert writer.load_spec(tmp_path, vibe, ask=lambda *_: pytest.fail("rewrote frozen prompts")) == saved


def test_checkpoint_style_is_saved_and_used_for_new_and_replacement_captions(writer, tmp_path, monkeypatch):
    import teacher_extension
    from lumen_studio.study import scene_prompts

    model = tmp_path / "prepared-model"
    model.mkdir()
    preference = model / writer.TRAINING_STYLE_FILE
    style = "hand-drawn anime illustration, clean ink outlines, cel-shaded colors"
    preference.write_text(style + "\n", encoding="utf-8")
    run = tmp_path / "run"
    vibe = "mage"
    splits = []

    def styled(settings, inputs):
        assert inputs["training_style"] == style
        assert writer.STYLE_GUIDANCE in settings["instructions"]
        splits.append(inputs["split"])
        if inputs["split"] == "evaluation_off_retry":
            return "served-model", {"scenes": [
                {"id": inputs["scenes"][0]["id"], "neutral": "Anime ink drawing of an office clerk"}
            ]}
        return completion(settings, inputs)

    def interrupt(settings, inputs):
        if splits:
            raise RuntimeError("interrupted")
        return styled(settings, inputs)

    with pytest.raises(RuntimeError, match="interrupted"):
        writer.load_spec(run, vibe, model_dir=model, ask=interrupt)
    preference.write_text("photorealistic", encoding="utf-8")
    spec = writer.load_spec(run, vibe, model_dir=model, ask=styled)
    assert spec["prompt_writer"]["training_style"] == style
    assert set(splits) == set(writer.GROUPS)
    assert writer.load_spec(run, vibe, model_dir=model, ask=lambda *_: pytest.fail("rewrote saved prompts")) == spec

    def request(settings, inputs, *, provider=None):
        return styled(settings, inputs)

    monkeypatch.setattr(scene_prompts, "request_batch", request)
    anchor = spec["search"][0]
    assert writer.rewrite_baseline(run, spec, anchor, [anchor["neutral"]]) == "Anime ink drawing of an office clerk"
    assert splits[-1] == "evaluation_off_retry"

    monkeypatch.setattr(teacher_extension, "request_batch", request)
    extension = teacher_extension.load_extension(run, spec["teaching_sha256"])
    scenes = {row["id"]: row for row in spec["teaching"]}
    added = teacher_extension.next_scenes(run, spec, scenes, {}, 1, 1, extension, None, None)
    assert len(added) == 1
    assert splits[-1] == "teaching"


@pytest.mark.parametrize("version", ["wardrobe-v0", "literal-v1", "literal-scene-v2"])
def test_saved_template_runs_never_contact_writer(writer, tmp_path, version):
    old = writer.library.spec("old phrase", version=version)
    (tmp_path / "spec.json").write_text(json.dumps(old))
    assert writer.load_spec(tmp_path, "old phrase", ask=lambda *_: pytest.fail("unexpected call")) == old


def test_injected_provider_supplies_writer_and_image_judges(writer, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from lumen_studio.study.judge import StudyJudge
    from lumen_studio.study.working_score import DrawingReader

    monkeypatch.delenv("NANOGPT_API_KEY", raising=False)
    calls = []

    class Provider:
        writer = {"model": "my-writer", "provider": "https://provider.example/v1"}

        def chat(self, body):
            assert body["model"] == self.writer["model"]
            served, batch = completion({}, json.loads(body["messages"][-1]["content"]))
            return {"model": served, "choices": [{"message": {"content": json.dumps(batch)}}]}

        def decide(self, role, images, state, questions):
            calls.append((role, images))
            return {question: 0.75 for question in questions}

    provider = Provider()
    plan = writer.load_spec(tmp_path, "an impossible tide", provider=provider)
    assert plan["prompt_writer"]["model"] == "my-writer"
    judge = StudyJudge(tmp_path, "an impossible tide", provider)
    assert judge._decide([SimpleNamespace(raw=b"image")], "source", {"effect": {}}) == {"effect": 0.75}
    assert DrawingReader(tmp_path, provider=provider).tile(b"tile") == 0.75
    assert calls == [("judge", [b"image"]), ("quality", [b"tile"])]


@pytest.mark.parametrize("field,value", [
    ("positive", "a neutral scene"), ("positive", "I cannot help with that."),
    ("neutral", "a street in impossible moonlight"),
])
def test_writer_rejects_leaking_refused_and_repeated_captions(writer, field, value):
    inputs = {"idea": "impossible moonlight", "scenes": [{"id": "a"}]}
    model, rows = completion({}, inputs)
    row = rows["scenes"][0]
    row["neutral"] = "a neutral scene"
    (row if field == "neutral" else row["treatments"][1])[field] = value
    with pytest.raises(RuntimeError):
        writer.generate_batch({}, inputs, lambda *_: (model, rows))


def test_partial_plan_uses_new_explicit_provider_and_batch_history(writer, tmp_path):
    class Provider:
        def __init__(self, name, stop=False):
            self.writer = {"model": name, "provider": name}
            self.stop = stop
            self.requests = []

        def chat(self, body):
            self.requests.append(body)
            if self.stop and len(self.requests) > 1:
                raise RuntimeError("interrupted")
            inputs = json.loads(body["messages"][-1]["content"])
            _, reply = completion({}, inputs)
            return {"choices": [{"message": {"content": json.dumps(reply)}}]}

    with pytest.raises(RuntimeError):
        writer.load_spec(tmp_path, "vapor halo", provider=Provider("first", stop=True))
    second = Provider("second")
    grid = writer.load_spec(tmp_path, "vapor halo", provider=second)
    assert grid["prompt_writer"]["model"] == "second"
    assert all(request["model"] == "second" for request in second.requests)
    assert json.loads(second.requests[1]["messages"][-1]["content"])["previous_neutrals_to_avoid"]


def test_old_drawing_auth_receipt_can_recover_and_null_defects_stay_unmeasured(tmp_path, monkeypatch):
    import io
    from types import SimpleNamespace
    from urllib.error import HTTPError
    from lumen_studio.study import working_score
    from lumen_studio.vibe_integrity import _check

    reader = working_score.DrawingReader(tmp_path)
    monkeypatch.setenv("NANOGPT_API_KEY", "fixture")
    def fail(*_args, **_kwargs):
        raise HTTPError("url", 402, "credits", {}, None)
    monkeypatch.setattr(working_score, "urlopen", fail)
    assert reader.tile(b"tile") is None
    assert not list(tmp_path.glob("*.json"))
    monkeypatch.setattr(working_score, "urlopen", lambda *_args, **_kwargs:
                        io.BytesIO(b'{"answers":{"broken_drawing":{"score":2}}}'))
    assert reader.tile(b"tile") == .5
    receipt, = tmp_path.glob("*.json")
    receipt.write_text(json.dumps({"response": {"http_status": 401}}))
    assert reader.tile(b"tile") == .5
    result = _check(SimpleNamespace(_decide=lambda *args: {"no_readable_image": None}), object())
    assert result["status"] == "unmeasured"

def test_new_panel_requests_spell_out_caption_schema_and_reuse_saved_old_batches(writer, tmp_path):
    from lumen_studio.contracts import atomic_json, digest

    vibe = "Soft evening light"
    grid = writer.library.scene_grid(vibe)
    grid["teaching"] = [dict(neutral="previously authored teaching shot")]
    settings = dict(model="fixture", instructions=writer.BRIEF)
    old_settings = dict(settings, instructions=writer.BRIEF.split("The user message")[0] +
        "Write distinct, neutral starting scenes suited to testing the idea. "
        "Avoid its cues, including synonyms and incidental lighting or colors that already express it. "
        "Return JSON with a scenes array containing one id and standalone neutral prompt per anchor.")
    anchors = [{k: r[k] for k in ("id", "framing")} for r in grid["watched"][:3]]
    old_inputs = dict(idea=vibe, split="watched", scenes=anchors)
    legacy = digest(dict(version=writer.library.WRITER_VERSION, writer=old_settings, inputs=old_inputs))
    atomic_json(tmp_path / "prompt-rewrites" / (legacy + ".json"),
                {"model": "first", "scenes": [dict(id=a["id"], neutral="frozen " + a["id"]) for a in anchors]})
    called = []

    def complete(settings, inputs):
        called.append(inputs)
        rows = inputs["response_schema"]["scenes"]
        assert [r["id"] for r in rows] == [a["id"] for a in inputs["scenes"]]
        assert all(set(r) == {"id", "neutral"} for r in rows)
        return "next", {"scenes": [dict(id=r["id"], neutral="new " + r["id"]) for r in rows]}

    writer.author_scenes(grid, tmp_path, settings, complete, groups=["watched"])
    assert len(called) == 1 and grid["watched"][0]["neutral"].startswith("frozen ")
    writer.author_scenes(grid, tmp_path, settings, lambda *_: pytest.fail("rewrote panels"), groups=["watched"])

"""The intended style is context for damage, independent of whether the edit worked."""

from copy import deepcopy
from io import BytesIO
import json

import pytest

from lumen_studio.study import working_score as ws


def answer(score):
    return {"answers": {"broken_drawing": {"type": "score", "score": score}}}


def test_legacy_drawing_receipt_still_matches(tmp_path, monkeypatch):
    # This filename was computed with the original request for b"tile" and the default model.
    path = tmp_path / "5ec61cda9e45888dbf28896de8ff3772a93ece24a8bde9caf2bc603643caa90f.json"
    path.write_text(json.dumps({"response": answer(3)}))
    monkeypatch.delenv("NANOGPT_API_KEY", raising=False)
    for options in ({}, {"intended_effect": None}):
        reader = ws.DrawingReader(tmp_path, **options)
        assert reader.measurement_identity is None
        assert reader.tile(b"tile") == .75


@pytest.mark.parametrize("bad", ["", "  ", 0, False, ["glass"]])
def test_reject_invalid_effect(tmp_path, bad):
    with pytest.raises(ValueError, match="nonempty phrase"):
        ws.DrawingReader(tmp_path, intended_effect=bad)


def test_intent_is_context_for_all_effects_and_never_a_damage_waiver(tmp_path):
    glass = ws.DrawingReader(tmp_path, intended_effect="stained glass")
    fluffy = ws.DrawingReader(tmp_path, intended_effect='fluffy "fur" 雪')
    assert glass.questions == fluffy.questions != ws.QUESTIONS
    for reader in (glass, fluffy):
        identity = json.loads(json.dumps(reader.measurement_identity))
        assert identity["intended_effect"] == reader.intended_effect
        assert json.dumps(reader.intended_effect, ensure_ascii=False) in identity["state"]
        assert identity["questions"] == reader.questions
        question = identity["questions"]["broken_drawing"]
        assert question["type"] == "score" and len(question["criteria"]) == 5
        assert "pane boundaries" in question["instructions"]
        assert "absent, subtle or strong" in question["instructions"]
        assert "accidentally fused shapes" in question["instructions"]
        reader.measurement_identity["questions"].clear()
        assert reader.questions == identity["questions"]


@pytest.mark.parametrize("injected", [False, True])
def test_prompt_and_model_bind_receipts_on_both_transports(tmp_path, monkeypatch, injected):
    calls = []

    class Provider:
        config = {"model": "one"}

        def decide(self, role, images, state, questions):
            calls.append((role, images, state, deepcopy(questions)))
            return answer(len(calls) - 1)

    def respond(request, timeout):
        payload = json.loads(request.data)
        calls.append(("quality", [b"tile"], payload["state"][0], payload["questions"]))
        return BytesIO(json.dumps(answer(len(calls) - 1)).encode())

    monkeypatch.setenv("NANOGPT_API_KEY", "fixture")
    monkeypatch.setattr(ws, "urlopen", respond)
    provider = Provider() if injected else None

    def read(**kwargs):
        return ws.DrawingReader(tmp_path, provider=provider, **kwargs).tile(b"tile")

    assert read() == read(intended_effect=None) == 0
    assert calls == [("quality", [b"tile"], ws.STATE, ws.QUESTIONS)]
    for index, effect in enumerate(("stained glass", "fluffy"), 1):
        reader = ws.DrawingReader(tmp_path, provider=provider, intended_effect=effect)
        assert reader.tile(b"tile") == read(intended_effect=effect) == index / 4
        assert calls[-1] == ("quality", [b"tile"], reader.state, reader.questions)

    # Either a changed question or a new model must miss, even with the same state.
    reader.questions["broken_drawing"]["instructions"] += " Revised."
    assert reader.tile(b"tile") == .75
    if injected:
        provider.config = {"model": "two"}
    assert read(intended_effect="fluffy", model="two") == 1
    assert len(calls) == 5
    directory = tmp_path / "provider" if injected else tmp_path
    requests = [json.loads(path.read_bytes())["request"] for path in directory.glob("*.json")]
    assert len(requests) == 5
    for _, _, state, questions in calls:
        assert any(row["state"] == state and row["questions"] == questions for row in requests)

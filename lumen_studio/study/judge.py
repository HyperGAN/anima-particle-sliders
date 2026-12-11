"""Retry explicit transient Jev HTTP errors without changing an earlier receipt."""

import fcntl
import hashlib
import json
from pathlib import Path
import time

from particle_sliders.alpha_tune_jev import JEV_MODEL, JEV_URL, JevJudge, _digest, _response_values

from ..contracts import atomic_json, digest


def provider_identity(provider):
    settings = getattr(provider, "config", getattr(provider, "identity", getattr(provider, "writer", {})))
    return dict(provider=type(provider).__qualname__ if provider else "Jev", settings=digest(settings))


def provider_decision(provider, receipts, role, images, state, questions):
    """Accept normalized values or native typed answers and retain successful measurements."""
    binding = dict(**provider_identity(provider), role=role, images=[hashlib.sha256(raw).hexdigest() for raw in images],
                   state=state, questions=questions)
    directory = Path(receipts) / "provider"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (digest(binding) + ".json")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            receipt = json.loads(path.read_bytes())
            if receipt["request"] != binding or receipt["values_sha256"] != digest(receipt["values"]):
                raise ValueError("Saved provider decision differs from its request or values")
            return receipt["values"]
        for delay in (1, 3, None):
            try:
                reply = provider.decide(role, images, state, questions)
            except Exception as exc:
                # SDKs expose HTTP status on the exception or its response. A custom
                # transport may have no status at all. Retry only the provider call.
                response = getattr(exc, "response", None)
                for status in (getattr(response, "status_code", None), getattr(exc, "status_code", None),
                               getattr(exc, "status", None), getattr(exc, "code", None)):
                    if isinstance(status, int) and 400 <= status < 500 and status not in (408, 429):
                        raise
                reply = None
            if isinstance(reply, dict):
                if "answers" in reply:
                    try:
                        values = _response_values({"answers": reply["answers"]}, questions)
                    except (ValueError, TypeError, KeyError, ZeroDivisionError):
                        return None
                else:
                    values = reply
                if (not isinstance(values, dict) or set(values) != set(questions)
                        or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in values.values())):
                    return None
                atomic_json(path, dict(request=binding, values=values, values_sha256=digest(values)))
                return values
            if delay is not None:
                time.sleep(delay)
    return None


def decide_each(judge, images, state, questions):
    """Measure every question in its own decision call; a joint call can let questions contaminate one another."""
    values = {}
    for name, question in questions.items():
        answer = judge._decide(images, state, {name: question})
        values[name] = answer.get(name) if answer else None
    return values


class StudyJudge(JevJudge):
    def __init__(self, receipts, concept, provider=None):
        super().__init__(receipts, concept)
        self.provider = provider

    def _decide(self, images, state, questions):
        if self.provider is not None:
            return provider_decision(self.provider, self.receipts, "judge", [im.raw for im in images], state, questions)
        values = super()._decide(images, state, questions)
        if values is not None:
            return values
        binding = dict(
            endpoint=JEV_URL,
            model=JEV_MODEL,
            state=state,
            questions=questions,
            images=[image.identity() for image in images],
        )
        key = _digest(binding)
        directory = self.receipts
        # A shared judge is often briefly unavailable. Each attempt keeps its own receipt, so a
        # reading that failed twice in one run is asked again later instead of staying unanswered.
        for attempt, delay in enumerate((1, 3, 10, 30, *[60] * 8), start=1):
            path = directory / f"{key}.json"
            if not path.is_file():
                # An in-flight request can still have reached the service.
                return None
            receipt = json.loads(path.read_text())
            if receipt["status"] != "http_error" or receipt["response"].get(
                "http_status"
            ) not in (408, 429, 500, 502, 503, 504):
                return None
            directory = self.receipts / f"http-retry-{attempt}"
            if not (directory / f"{key}.json").is_file():
                time.sleep(delay)
            values = JevJudge(directory, self.concept)._decide(images, state, questions)
            if values is not None:
                return values
        return None

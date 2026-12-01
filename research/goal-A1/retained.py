"""Read a shipped Jev or Mercury cache by exact request binding without network access."""

from hashlib import sha256
import json
from pathlib import Path

from particle_sliders.alpha_tune_jev import JEV_MODEL, JEV_URL, _digest, _response_values
from lumen_studio.study import working_score as ws


class RetainedReaders:
    def __init__(self, jev_dirs, mercury_dirs):
        self.jev_dirs = tuple(map(Path, jev_dirs))
        self.mercury_dirs = tuple(map(Path, mercury_dirs))
        self.keys = {"jev": {}, "mercury": {}}

    def _decide(self, images, state, questions):
        request = dict(endpoint=JEV_URL, model=JEV_MODEL, state=state, questions=questions,
                       images=[im.identity() for im in images])
        key = _digest(request)
        self.keys["jev"].setdefault(key, False)
        for folder in self.jev_dirs:
            path = folder / (key + ".json")
            if path.is_file():
                row = json.loads(path.read_bytes())
                if row["request"] != request or _digest(row["response"]) != row["response_sha256"]:
                    raise ValueError(f"Changed Jev receipt {key}")
                if row["status"] == "ok":
                    value = _response_values(row["response"], questions)
                    self.keys["jev"][key] = True
                    return value
        return None

    def tile(self, raw):
        request = dict(version=ws.VERSION, model=ws.MODEL, state=ws.STATE, questions=ws.QUESTIONS,
                       tile=sha256(raw).hexdigest())
        key = sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        self.keys["mercury"].setdefault(key, False)
        for folder in self.mercury_dirs:
            path = folder / (key + ".json")
            if path.is_file():
                row = json.loads(path.read_bytes())
                if row["request"] != request or row["response"].get("model") not in (ws.MODEL, "mercury-decide"):
                    raise ValueError(f"Changed Mercury receipt {key}")
                value = ws.DrawingReader._reading(row["response"])
                if value is not None:
                    self.keys["mercury"][key] = True
                    return value
        return None

    def broken(self, path):
        return ws.DrawingReader.broken(self, path)

    def coverage(self):
        return {model: dict(requests=len(keys), hits=sum(keys.values()),
                            missing=sorted(k for k, found in keys.items() if not found))
                for model, keys in self.keys.items()}

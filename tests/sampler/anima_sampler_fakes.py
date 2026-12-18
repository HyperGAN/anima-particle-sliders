"""CPU helpers for the core sampler tests: toy Anima headers and a fake native runtime (no torch)."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anima_particle_sliders import header  # noqa: E402


def anima_record(*, fmt=header.JOINT2_FORMAT, model=header.TURBO_MODEL, depth=None, alpha=None, **extra):
    if depth is None:
        depth = header.TURBO_DEPTH if model == header.TURBO_MODEL else 4
    architecture = (dict(header.JOINT2_ARCHITECTURE) if fmt == header.JOINT2_FORMAT
                    else {"rank": 8, "particles": 128, "particle_dim": 4, "router_width": 16,
                          "branch_width": 48, "targets": header.TARGETS})
    record = {"format": fmt, "architecture": architecture,
              "targets": [] if fmt in header.CAPTION_FORMATS else header.native_targets(depth),
              "model_identity": {"model": model, "sha256": "b" * 64, "identity_schema": "portable-model-v1",
                                 "environment_sha256": "c" * 64, "runtime_sha256": "d" * 64},
              "normalization": {"response_scale": 1}, "manifest_sha256": "0" * 64, "step": 448,
              "weights": "live"}
    if alpha is not None:
        from particle_sliders.calibration import calibrate
        record.update(calibrate(alpha, method="toy-search"))
    record.update(extra)
    return record


def write_slider(path, value=1.0, **record):
    """A joint2-shaped Anima export header around one tiny tensor."""
    import numpy as np
    from safetensors.numpy import save_file

    save_file({"particles": np.full((2, 4), value, dtype=np.float32)}, str(path),
              metadata={"anima": json.dumps(anima_record(**record), sort_keys=True)})
    return Path(path)


class FakeImage:
    def __init__(self, tag):
        self.tag = tag

    def save(self, path, format=None, **kwargs):
        Path(path).write_bytes(json.dumps({"format": format, **self.tag}, sort_keys=True).encode())


class FakeMixer:
    def __init__(self):
        self.adapters, self.strengths, self.seen = {}, {}, []

    def add(self, name, adapter):
        if name in self.adapters:
            raise ValueError(f"Duplicate adapter {name}")
        self.adapters[name] = adapter
        self.strengths[name] = 0.0

    class _Scope:
        def __init__(self, mixer, values):
            self.mixer, self.values = mixer, values

        def __enter__(self):
            self.before = self.mixer.strengths
            self.mixer.strengths = dict(self.values)
            self.mixer.seen.append(dict(self.values))

        def __exit__(self, *exc):
            self.mixer.strengths = self.before

    def scales(self, values):
        return self._Scope(self, values)


class FakeRuntime:
    identity = {"model": header.TURBO_MODEL}

    def __init__(self):
        self.mixer = FakeMixer()
        self.renders = []
        self.closed = False

    def render(self, prompt, seed, width=768, height=768, steps=10, **kwargs):
        # The "image" records exactly what reached the native mixer.
        doses = {self.mixer.adapters[name]["sha"]: value for name, value in self.mixer.strengths.items() if value}
        self.renders.append(dict(prompt=prompt, seed=seed, width=width, height=height, steps=steps, doses=doses))
        return FakeImage(dict(prompt=prompt, seed=seed, doses=doses, steps=steps))

    def close(self):
        self.closed = True


def fake(cls):
    """A product sampler whose native runtime and loader are CPU fakes."""

    class Fake(cls):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.loads = []

        def _open_runtime(self):
            return FakeRuntime()

        def _load_adapter(self, runtime, path):
            from particle_sliders.sampling.rack import file_sha256
            self.loads.append(Path(path).name)
            return {"sha": file_sha256(path)}

    Fake.__name__ = "Fake" + cls.__name__
    return Fake

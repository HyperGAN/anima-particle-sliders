"""Native sampling settings stored with the prepared Anima model."""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class SamplingProfile:
    mode: str
    steps: int
    cfg: float
    shift: float
    sampler: str
    scheduler: str

    @property
    def label(self):
        if self.mode == "turbo":
            return "Euler10-CFG1"
        return f"DPM++ 2M, {self.scheduler}, {self.steps} steps, CFG {self.cfg:g}, shift {self.shift:g}"


TURBO = SamplingProfile("turbo", 10, 1., 3., "euler", "flowmatch")
TURBO_MODEL = "circlestone-labs/Anima:turbo-v1.1"
REGULAR_MODEL = "anima:non-turbo"


def non_turbo(steps=35, cfg=4.5, shift=3.):
    if type(steps) is not int or not 2 <= steps <= 1000:
        raise ValueError("Sampling steps must be between 2 and 1000")
    if any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in (cfg, shift)):
        raise ValueError("CFG and flow shift must be finite and positive")
    return SamplingProfile("non-turbo", steps, cfg, shift, "dpmpp_2m", "simple")


def model_profile(model_dir):
    lock = json.loads((Path(model_dir) / "anima-lock.json").read_text())
    if lock["model"] == TURBO_MODEL:
        return TURBO
    if lock["model"] == REGULAR_MODEL:
        p = lock["sampling"]
        profile = non_turbo(p["steps"], p["cfg"], p["shift"])
        if asdict(profile) == p:
            return profile
    raise ValueError("Unrecognized prepared Anima model or sampling profile")


def sampling(runtime):
    return getattr(runtime, "sampling", TURBO)


def load_runtime(model_dir, device="cuda:0", *, mode=None, **kwargs):
    profile = model_profile(model_dir)
    if mode and mode != profile.mode:
        raise ValueError(f"Requested {mode} but the prepared model is {profile.mode}")
    if profile.mode == "non-turbo":
        from .backends.regular import RegularRuntime
        return RegularRuntime(model_dir, device, **kwargs)
    from .backends.anima import TurboRuntime
    return TurboRuntime(model_dir, device, **kwargs)

"""Anima's activation-matched provider for the core particle-slider merge task."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from .particle_merge import fit, load_for_runtime


_STAGED = ContextVar("anima_merge_runtime", default=None)
DEFAULT_PROMPT = "A portrait in natural light, a street and buildings in the background"


@contextmanager
def use_runtime(runtime, *, progress=None):
    """Fit against a worker's already-staged model in the current execution context."""
    token = _STAGED.set((runtime, progress))
    try:
        yield
    finally:
        _STAGED.reset(token)


def merge(request):
    if request["model"] not in {"anima", "anima-2b"}:
        raise ValueError("Expected an Anima Turbo v1.1 merge")
    options = request["options"]
    unknown = options.keys() - {"model_dir", "device", "prompt", "seed", "width", "height"}
    if unknown:
        raise ValueError(f"Unknown Anima merge options: {sorted(unknown)}")
    prompt = options.get("prompt") or DEFAULT_PROMPT
    seed = options.get("seed", 42)
    width, height = (options.get(key, 512) for key in ("width", "height"))
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a calibration prompt")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Expected an unsigned 64-bit calibration seed")
    if any(type(n) is not int or not 512 <= n <= 1536 or n % 16 for n in (width, height)):
        raise ValueError("Anima dimensions must be 512–1536 and divisible by 16")

    staged = _STAGED.get()
    if staged is None:
        from .backends.anima import TurboRuntime
        if not options.get("model_dir"):
            raise ValueError("Anima fitting needs the local converted model in options.model_dir")
        runtime = TurboRuntime(options["model_dir"], device=options.get("device", "cuda:0"))
        progress = None
    else:
        runtime, progress = staged
        if options.get("model_dir") and Path(options["model_dir"]).resolve() != runtime.model_dir.resolve():
            raise ValueError("Staged Anima model differs from the requested model directory")
        if options.get("device") and str(runtime.device) != options["device"]:
            raise ValueError("Staged Anima device differs from the requested device")

    mixer = runtime.mixer
    original_handles = len(mixer.handles)
    original_strengths = mixer.strengths
    scales = {}
    try:
        # A private name keeps the caller's existing rack intact and gives
        # each source its own independent router, including repeated files.
        for i, source in enumerate(request["sources"]):
            name = f"__merge_{i:02d}"
            while name in mixer.adapters:
                name += "_"
            adapter = load_for_runtime(runtime, source["path"])
            scales[name] = source["weight"]
            mixer.add(name, adapter)
        scores, _ = fit(runtime, scales, prompt, seed, width, height, Path(request["output"]),
                        progress or (lambda step, message: None))
        return {"method": "particle_union_v3", "scores": scores}
    finally:
        for handle in mixer.handles[original_handles:]:
            handle.remove()
        del mixer.handles[original_handles:]
        for name in scales:
            mixer.adapters.pop(name, None)
            original_strengths.pop(name, None)
        mixer.strengths = original_strengths

"""Anima samplers for ``particle_sliders.sampling`` (one per sliders.ntcai.xyz model ID).

Core owns the request, the rack (which sliders, at what dose), exact merges and
every agent surface; this module only renders. A render loads the pinned house
runtime (``TurboRuntime`` or the prepared non-Turbo ``RegularRuntime``) once,
admits each slider through ``lumen_studio.particle_merge.load_for_runtime`` (the
house identity gate), registers it on the runtime's routed Mixer and renders
inside ``mixer.scales({slider: dose})``. The Mixer is additive, so a rack of
joint2 sliders, and an exact union expanded back into that rack, render in one
native pass with no fitted merge. Strength 0 is the exact base by construction.

Dose: core's ``effective_dose = strength * alpha`` with alpha read from each
file's ``anima`` record. Anima exports record no ``alpha_detail`` today, so they
serve at alpha 1.0 (with core's UncalibratedWarning), which is the raw mixer
weight sliders.ntcai.xyz sends. Unit-strength exports already carry their
searched strength in their tensors and serve the same way.
"""

from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
import threading
import time

from particle_sliders.sampling import RequestError, Sampler, SamplerInfo

from . import header

REPO = "https://github.com/HyperGAN/anima-particle-sliders"
LINKS = {
    "code": f"{REPO}/blob/main/anima_particle_sliders/sampler.py",
    "docs": f"{REPO}/blob/main/SAMPLER.md",
    "comfyui": f"{REPO}/blob/main/COMFYUI.md",
    "standalone": "https://github.com/255BITS/anima-sampler",
}
FORMATS = ("png", "webp")
MAX_RESIDENT = 12


def _turbo_options():
    return {
        "width": {"type": "integer", "default": 512, "help": "multiple of 16, 256 to 2048"},
        "height": {"type": "integer", "default": 512, "help": "multiple of 16, 256 to 2048"},
        "steps": {"type": "integer", "default": 10, "help": "Euler steps at CFG 1 (Turbo profile: 10)"},
        "format": {"type": "string", "default": "png", "enum": list(FORMATS)},
    }


class AnimaSampler(Sampler):
    """Anima Turbo v1.1 (``anima-2b``): ten Euler steps, CFG 1, no negative prompt."""

    info = SamplerInfo(
        model="anima-2b", name="Anima Turbo", modality="image", outputs=FORMATS,
        aliases=("anima", "anima-turbo", "anima-particle-sliders", "anima-2b-turbo"),
        merge_modes=("exact",), options=_turbo_options(), adapter_formats=header.ALL_FORMATS,
        comfyui="plugin",
        links={**LINKS, "base_model": "https://huggingface.co/CircleStoneLabs/Anima-Turbo-v1.1"},
        notes=(
            "Native pLoRA sliders on the routed Mixer; a rack of joint2 sliders renders additively, "
            "so exact merges expand back into the rack.",
            "Dose is strength x alpha (core rule). Anima exports record no alpha_detail, so they serve "
            "at alpha 1.0, the raw mixer weight the site uses.",
            "Two or more older routed (non-joint2) sliders need a fitted merge, as in the site's "
            "ComfyUI loader; this sampler refuses that rack.",
            "Set ANIMA_TURBO_MODEL_DIR (or ANIMA_MODEL_DIR) to the prepared Turbo v1.1 model.",
        ),
    )
    base_model = header.TURBO_MODEL
    formats = header.ALL_FORMATS
    mode = "turbo"
    default_steps = 10
    model_dir_env = ("ANIMA_TURBO_MODEL_DIR", "ANIMA_MODEL_DIR")
    #: Sliders act on the conditional branch only (guided non-Turbo profile).
    conditional_only = False
    #: Refuse a multi-slider rack with no joint2 slider (older routed formats).
    routed_rack_needs_merge = True

    def __init__(self, model_dir=None, device=None, *, max_resident=None, verify=True):
        self.model_dir = model_dir
        self.device = device or os.environ.get("ANIMA_DEVICE", "cuda:0")
        self.max_resident = int(max_resident or os.environ.get("ANIMA_MAX_RESIDENT_SLIDERS", MAX_RESIDENT))
        self.verify = verify
        self._runtime = None
        self._resident = OrderedDict()  # sha256 -> mixer name
        self._lock = threading.RLock()

    # -- native hooks (tests replace these two) --------------------------------
    def _open_runtime(self):
        model_dir = self.model_dir or next(
            (os.environ[name] for name in self.model_dir_env if os.environ.get(name)), None)
        if not model_dir:
            raise RequestError(f"{self.info.model} needs its prepared model: set {self.model_dir_env[0]}")
        if self.mode == "non-turbo":
            from lumen_studio.model_profiles import load_runtime

            return load_runtime(str(model_dir), device=self.device, mode="non-turbo", verify=self.verify)
        from lumen_studio.backends.anima import TurboRuntime

        return TurboRuntime(str(model_dir), device=self.device, verify=self.verify)

    def _load_adapter(self, runtime, path):
        from lumen_studio.particle_merge import load_for_runtime

        return load_for_runtime(runtime, str(path))

    # -- core contract ----------------------------------------------------------
    def validate_adapter(self, path, model):
        record = header.read_record(path)
        header.check(record, base_model=self.base_model, formats=self.formats, name=Path(path).name)
        return header.cohort(record, model)

    def warm(self):
        """Load the base model now (the standalone service warms it at start).

        Not named ``load``: core's registry treats any factory with a ``load``
        attribute as an entry point.
        """
        with self._lock:
            if self._runtime is None:
                self._runtime = self._open_runtime()
            return self._runtime

    @property
    def identity(self):
        return getattr(self._runtime, "identity", None)

    def render(self, request, rack, output):
        options = self._options(request)
        if (request.negative_prompt or "").strip():
            raise RequestError(f"{self.info.model} has no negative prompt")
        self._check_rack(rack)
        with self._lock:
            runtime = self.warm()
            scales = {}
            started = time.monotonic()
            for leaf in rack:
                name = self._ensure(runtime, leaf)
                scales[name] = scales.get(name, 0.0) + leaf.dose
            load_seconds = time.monotonic() - started
            self._evict(keep=scales)
            with runtime.mixer.scales(scales):
                image = runtime.render(request.prompt, request.seed, width=options["width"],
                                       height=options["height"], steps=options["steps"])
        if options["format"] == "webp":
            image.save(output, format="WEBP", lossless=True)
        else:
            image.save(output, format="PNG")
        sampling = getattr(runtime, "sampling", None)
        return {"width": options["width"], "height": options["height"],
                "steps": options["steps"] if options["steps"] is not None else getattr(sampling, "steps", None),
                "profile": getattr(sampling, "label", "Euler, CFG 1"), "base_model": self.base_model,
                "load_seconds": round(load_seconds, 3)}

    def comfy_attach(self, model_patcher, rack):
        from .comfy import attach

        self._check_rack(rack)
        return attach(model_patcher, rack, base_model=self.base_model,
                      conditional_only=self.conditional_only,
                      routed_rack_needs_merge=self.routed_rack_needs_merge)

    def evict(self, sha256):
        """Drop one resident slider; returns whether it was resident."""
        with self._lock:
            name = self._resident.pop(sha256, None)
            if name is not None and self._runtime is not None:
                self._runtime.mixer.adapters.pop(name, None)
                self._runtime.mixer.strengths.pop(name, None)
            return name is not None

    def unload(self):
        with self._lock:
            runtime, self._runtime = self._runtime, None
            self._resident.clear()
            if runtime is not None:
                runtime.close()

    def health(self):
        return {"model": self.info.model, "status": "ok", "base_model": self.base_model,
                "loaded": self._runtime is not None, "device": self.device,
                "resident_sliders": list(self._resident), "identity": self.identity}

    # -- internals ----------------------------------------------------------------
    def _options(self, request):
        options = dict(request.options)
        unknown = set(options) - set(self.info.options)
        if unknown:
            raise RequestError(f"{self.info.model} has no option {sorted(unknown)[0]!r}")
        out = {"format": options.get("format", "png")}
        if out["format"] not in FORMATS:
            raise RequestError(f"{self.info.model} writes {', '.join(FORMATS)}")
        for key in ("width", "height"):
            value = options.get(key, self.info.options[key]["default"])
            if type(value) is not int or not 256 <= value <= 2048 or value % 16:
                raise RequestError(f"{key} must be a multiple of 16 from 256 to 2048")
            out[key] = value
        steps = options.get("steps", self.default_steps)
        if steps is not None and (type(steps) is not int or not 1 <= steps <= 100):
            raise RequestError("steps must be an integer from 1 to 100")
        out["steps"] = steps
        return out

    def _check_rack(self, rack):
        records = []
        for leaf in rack:
            try:
                record = header.read_record(leaf.path)
                header.check(record, base_model=self.base_model, formats=self.formats,
                             name=leaf.label or leaf.sha256[:12])
            except header.AdapterError as error:
                raise RequestError(str(error)) from error
            records.append(record)
        if (self.routed_rack_needs_merge and len(records) > 1
                and not any(header.is_joint2(record) for record in records)):
            raise RequestError("Mixing only older routed Anima sliders needs a fitted merge; "
                               "use joint2 sliders or a fitted Studio merge")
        return records

    def _ensure(self, runtime, leaf):
        name = self._resident.get(leaf.sha256)
        if name is not None:
            self._resident.move_to_end(leaf.sha256)
            return name
        name = f"slider_{leaf.sha256[:16]}"
        # Reads every tensor: union leaves live in a temporary directory.
        adapter = self._load_adapter(runtime, leaf.path)
        runtime.mixer.add(name, adapter)
        self._resident[leaf.sha256] = name
        return name

    def _evict(self, keep):
        for sha256, name in list(self._resident.items()):
            if len(self._resident) <= self.max_resident:
                break
            if name not in keep:
                self.evict(sha256)


class AnimaNonTurboSampler(AnimaSampler):
    """Prepared non-Turbo Anima (``anima-2b-non-turbo``): the checkpoint's own guided profile."""

    info = SamplerInfo(
        model="anima-2b-non-turbo", name="Anima (non-Turbo)", modality="image", outputs=FORMATS,
        aliases=("anima-base", "anima-non-turbo"), merge_modes=("exact",),
        options={**_turbo_options(),
                 "steps": {"type": "integer", "default": None,
                           "help": "must equal the prepared model's profile (e.g. 35 DPM++ 2M steps)"}},
        adapter_formats=header.ALL_FORMATS, comfyui="plugin",
        links={**LINKS, "base_model": "https://huggingface.co/circlestone-labs/Anima"},
        notes=(
            "Renders the prepared non-Turbo model's locked profile (sampler, steps, CFG, shift). "
            "Sliders act on the conditional branch only; the CFG negative pass is the base.",
            "Dose is strength x alpha (core rule); exports without alpha_detail serve at alpha 1.0.",
            "Set ANIMA_NON_TURBO_MODEL_DIR (or ANIMA_MODEL_DIR) to the prepared model.",
        ),
    )
    base_model = header.REGULAR_MODEL
    mode = "non-turbo"
    default_steps = None
    model_dir_env = ("ANIMA_NON_TURBO_MODEL_DIR", "ANIMA_MODEL_DIR")
    conditional_only = True
    routed_rack_needs_merge = False  # the site renders non-Turbo as a direct rack


def _comparison(model, name, alias, product):
    note = (f"Comparison arm on the Turbo v1.1 base. sliders.ntcai.xyz renders it from the {product} "
            "product checkout; point PYTHONPATH at that checkout's lumen_studio. Local worker only.")
    return SamplerInfo(
        model=model, name=name, modality="image", outputs=FORMATS, aliases=(alias,),
        merge_modes=("exact",), options=_turbo_options(), adapter_formats=header.ALL_FORMATS,
        comfyui="plugin", links=dict(LINKS),
        notes=(note, "Exact merges never mix arms: the model ID is part of each union's cohort.",
               "Dose is strength x alpha (core rule); exports without alpha_detail serve at alpha 1.0."))


class AnimaGmixSampler(AnimaSampler):
    info = _comparison("anima-2b-gmix", "Anima Turbo · gmix baseline", "anima-gmix", "gmix-base")
    routed_rack_needs_merge = False  # the site renders comparison arms as a direct rack


class AnimaV2Sampler(AnimaSampler):
    info = _comparison("anima-2b-v2", "Anima Turbo · paired cycle28", "anima-v2", "anima-v2")
    routed_rack_needs_merge = False


class AnimaPairedCandidateSampler(AnimaSampler):
    info = _comparison("anima-2b-paired-candidate", "Anima Turbo · paired toy challenger",
                       "anima-paired-candidate", "anima-v2 (paired-candidate profile)")
    routed_rack_needs_merge = False


SAMPLERS = (AnimaSampler, AnimaNonTurboSampler, AnimaGmixSampler, AnimaV2Sampler, AnimaPairedCandidateSampler)


def for_base(model):
    """The sampler class for a prepared model's recorded base string."""
    for cls in SAMPLERS:
        if cls.base_model == model and cls.info.model in ("anima-2b", "anima-2b-non-turbo"):
            return cls
    raise RequestError(f"no Anima sampler for base {model!r}")

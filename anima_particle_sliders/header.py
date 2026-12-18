"""Read and check an Anima slider's safetensors header without torch.

Every Anima export carries one JSON record under the ``anima`` metadata key
(``lumen_studio.particles.ParticleAdapter.export``). These checks mirror what
the native loaders admit (``lumen_studio.particle_merge.load_for_runtime``,
``particle_io.ParticleNetwork.load``) so a foreign file is refused from its
header, before any GPU load. The constants are copied from lumen_studio and
``particle_sliders.joint2``; ``tests/sampler/test_header_constants.py`` fails
if they drift.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct

RECORD_KEY = "anima"
UNION_KEY = "particle_slider_union"
MAX_HEADER = 100 * 1024 * 1024

TURBO_MODEL = "circlestone-labs/Anima:turbo-v1.1"  # lumen_studio.model_profiles.TURBO_MODEL
REGULAR_MODEL = "anima:non-turbo"  # lumen_studio.model_profiles.REGULAR_MODEL

JOINT2_FORMAT = "anima-turbo-joint2-sharednet-particles-v1"  # particles.JOINT2_FORMAT
ROUTED_FORMAT = "anima-turbo-routed-particles-v1"  # particles.FORMAT
DPERPOS_FORMAT = "anima-turbo-dperpos-particles-v1"  # particles.V2_FORMAT
ROUTED_ALPHA_FORMAT = "anima-turbo-routed-particles-alpha-v2"  # alpha_adapter.ALPHA_FORMAT
SINGLE_FORMAT = "anima-turbo-single-particle-alpha-v1"  # single_particle.ORIGINAL_FORMAT
SINGLE_ALPHA_FORMAT = "anima-turbo-single-particle-alpha-v2"  # single_particle.ALPHA_FORMAT
FITTED_UNION_FORMAT = "anima-turbo-routed-particle-union-v3"  # particle_merge.FORMAT
FITTED_V2_UNION_FORMAT = "anima-turbo-routed-particle-union-v4"  # particle_merge.V2_UNION_FORMAT
CAPTION_FIELD_FORMAT = "anima-turbo-shared-caption-field-v1"  # response_noise.FORMAT
CAPTION_SCALAR_FORMAT = "anima-turbo-shared-caption-scalar-v1"  # response_noise.SCALAR_FORMAT

# Formats load_for_runtime admits. Caption-field adapters edit the text field
# and have no projection targets.
NATIVE_FORMATS = (JOINT2_FORMAT, ROUTED_FORMAT, DPERPOS_FORMAT, ROUTED_ALPHA_FORMAT, SINGLE_FORMAT,
                  SINGLE_ALPHA_FORMAT, FITTED_UNION_FORMAT, FITTED_V2_UNION_FORMAT)
CAPTION_FORMATS = (CAPTION_FIELD_FORMAT, CAPTION_SCALAR_FORMAT)
ALL_FORMATS = NATIVE_FORMATS + CAPTION_FORMATS

JOINT2_PROFILE = "particle-joint2-r16-v1"  # particle_sliders.joint2.PROFILE
TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]  # particles.ARCHITECTURE["targets"]
# particles.JOINT2_ARCHITECTURE: the routed ARCHITECTURE with the joint2
# shared-net generator's geometry (particle_sliders.joint2) and no branch_width.
JOINT2_ARCHITECTURE = {"rank": 16, "particles": 256, "particle_dim": 4, "router_width": 16,
                       "targets": TARGETS, "alpha": 8, "generator": "shared-net", "net_width": 384,
                       "shared_net": True, "formulation": JOINT2_PROFILE}
TURBO_DEPTH = 28  # particle_io.ParticleNetwork.load: Turbo v1.1 has 28 blocks


class AdapterError(ValueError):
    """An adapter file is not a native Anima slider for this model."""


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def read_metadata(path):
    """Return the safetensors ``__metadata__`` dict, reading only the header."""
    path = Path(path)
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise AdapterError(f"{path.name} is not a safetensors file")
        size = struct.unpack("<Q", prefix)[0]
        if not 2 <= size <= MAX_HEADER:
            raise AdapterError(f"{path.name} has an invalid safetensors header")
        raw = stream.read(size)
    try:
        header = json.loads(raw)
    except (ValueError, UnicodeError) as error:
        raise AdapterError(f"{path.name} has an unreadable safetensors header") from error
    if not isinstance(header, dict):
        raise AdapterError(f"{path.name} has an invalid safetensors header")
    metadata = header.get("__metadata__") or {}
    if not isinstance(metadata, dict):
        raise AdapterError(f"{path.name} has invalid safetensors metadata")
    return metadata


def read_record(path):
    """Return the ``anima`` record of one native adapter file."""
    metadata = read_metadata(path)
    if UNION_KEY in metadata:
        raise AdapterError(f"{Path(path).name} is an exact union; expand it into its sliders first")
    if RECORD_KEY not in metadata:
        raise AdapterError(f"{Path(path).name} carries no Anima slider record")
    try:
        record = json.loads(metadata[RECORD_KEY])
    except (TypeError, ValueError) as error:
        raise AdapterError(f"{Path(path).name} has an unreadable Anima record") from error
    if not isinstance(record, dict):
        raise AdapterError(f"{Path(path).name} has an invalid Anima record")
    return record


def native_targets(depth):
    """Every attention projection, in the order the native loaders require."""
    return [f"transformer_blocks.{i}.{a}.{p}" for i in range(depth)
            for a in ("attn1", "attn2") for p in TARGETS]


def recorded_model(record):
    identity = record.get("model_identity")
    return identity.get("model") if isinstance(identity, dict) else None


def is_joint2(record):
    return record.get("format") == JOINT2_FORMAT


def check(record, *, base_model, formats=ALL_FORMATS, name="adapter"):
    """Raise ``AdapterError`` unless ``record`` is a native slider for ``base_model``."""
    fmt = record.get("format")
    if fmt not in formats:
        raise AdapterError(f"{name} has Anima format {fmt!r}, which this model does not load")
    model = recorded_model(record)
    if model != base_model:
        raise AdapterError(f"{name} was made for {model!r}, not {base_model!r}")
    architecture = record.get("architecture")
    if not isinstance(architecture, dict):
        raise AdapterError(f"{name} records no adapter architecture")
    if fmt == JOINT2_FORMAT and architecture != JOINT2_ARCHITECTURE:
        raise AdapterError(f"{name} is not the {JOINT2_PROFILE} shared-net architecture")
    targets = record.get("targets")
    if not isinstance(targets, list):
        raise AdapterError(f"{name} records no projection targets")
    if fmt in CAPTION_FORMATS:
        if targets:
            raise AdapterError(f"{name} is a caption-field adapter with projection targets")
        return
    depth = TURBO_DEPTH if base_model == TURBO_MODEL else len(targets) // 8
    if not depth or targets != native_targets(depth):
        raise AdapterError(f"{name} does not target every Anima attention projection in native order")


def cohort(record, model):
    """The native identity every leaf of one exact union must share.

    The base is named by model string, not by its prepared-lock digest: the
    house identity gate admits some sliders recorded under an earlier lock,
    and it still runs on every leaf at load.
    """
    return {"model": model, "base_model": recorded_model(record),
            "format": record.get("format"), "architecture_sha256": _digest(record.get("architecture")),
            "targets_sha256": _digest(record.get("targets"))}

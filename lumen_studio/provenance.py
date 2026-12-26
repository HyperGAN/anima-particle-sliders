"""Immutable runtime identity includes weights, source, scheduler and environment."""
import importlib.metadata
import json
import os
from pathlib import Path

from .contracts import digest, file_hash

ROOT = Path(__file__).resolve().parents[1]


def runtime_source(name):
    """Hash the actual algorithm after extracting its byte-identical core.

    The historical identity key remains vendor/reference.py. Its local file is
    now a compatibility import; the installed implementation supplies the bytes.
    A changed core implementation therefore changes the checkpoint identity.
    """
    if name == "vendor/reference.py":
        from particle_sliders import reference
        return Path(reference.__file__)
    return ROOT / "lumen_studio" / name


_PORTABLE_KEYS = ("model", "sha256", "identity_schema", "environment_sha256")
_PORTABLE_TRAINER_UPDATES = (
    ("7fcb34ddfcf58aa2289867ed7cb638bb82cd37685fcdaecec2bb2bab28f86729",
     "c423e4644cc07109e59082b8a435aef2e49e7c80d260f88335fb4085b9fa9f3f"),
    ("73c26ba9f76a9d5e2bd04b5fd2294bae29ecf0e1df1bb3f6e45c04013a1e3892",
     "c7bb48cf06df34518b06d1f4f1924db4c352712d37b5a54c2bc91d82b0f68534"),
)


def released_identity():
    return json.loads((ROOT / "configs/anima/released-identity.json").read_text())


def same_portable_model(recorded, current):
    """Converted Anima model and environment, without the shared-core runtime hash."""
    return isinstance(recorded, dict) and isinstance(current, dict) and all(
        recorded.get(key) == current.get(key) for key in _PORTABLE_KEYS)


def _before_hypergan(current, replay):
    """Map the exact new renderer to its verified predecessor for RAW inference only."""
    if (not isinstance(current, dict) or current.get("identity_schema") != "portable-model-v1"
            or not isinstance(current.get("model"), str) or not current.get("sha256")):
        return None
    if current.get("environment_sha256") != replay["current_environment"]:
        return None
    model = replay["models"].get(current.get("model"))
    if model and current.get("runtime_sha256") == model["current_runtime"]:
        return dict(current, environment_sha256=replay["recorded_environment"],
                    runtime_sha256=model["recorded_runtime"])
    return None


def before_hypergan(current):
    replay = json.loads((ROOT / "configs/anima/hypergan-replay.json").read_text())
    return _before_hypergan(current, replay)


def checkpoint_identity_accepted(recorded, current):
    """Verify an exported slider for inference; training resume and caches use their own identities."""
    if recorded == current:
        return True
    replay = json.loads((ROOT / "configs/anima/hypergan-replay.json").read_text())
    previous = _before_hypergan(current, replay)
    if previous is not None:
        # These trainer upgrades left the two verified renderers unchanged.
        # A portable RAW can move forward only with identical model bytes.
        if any(recorded == dict(current, environment_sha256=stamp)
               for stamp in replay["prior_environments"]):
            return True
        # The earlier release's portable trainer update still applies to this
        # exact renderer. It never transfers FULL or cache ownership.
        if recorded == previous:
            return True
        current = previous
    if isinstance(current, dict) and any(
        current.get("environment_sha256") == new and recorded == dict(current, environment_sha256=old)
        for old, new in _PORTABLE_TRAINER_UPDATES
    ):
        # These exact lock changes leave the portable model and renderer
        # identity intact. FULL and teacher-cache admission stay source-bound.
        return True
    if isinstance(recorded, dict) and recorded.get("model") == "anima:non-turbo":
        # Exact directional inference replay across the HTTP/file-lock refresh.
        proof = json.loads((ROOT / "configs/anima/deltamix-inference-compatibility.json").read_bytes())
        return recorded == proof["recorded"] and current == proof["current"]
    released = released_identity()
    if recorded != released:
        return False
    if same_portable_model(current, released):
        return True
    # This exact converted Turbo v1.1 runtime was validated with the released
    # 224-branch sliders. The admission is directional and covers no other
    # environment, model, or implementation.
    return current == dict(released,
        environment_sha256="74c6c1ec0a5cf3e6f8ca33755efd21a2a7c6448270430cb2032aef11176e8a29",
        runtime_sha256="79a45d5209f7b533fca589b1833f960a9f30c41b043e0709c86404f6f04bc917")


def cache_runtime_compatibility(model_dir, recorded, current, cache_fingerprint):
    """Return evidence hash for explicitly verified reuse of older frozen targets.

    Source changes normally invalidate caches. A narrowly scoped certificate may
    attest that an exact set of existing single-image teacher caches is unchanged
    by a runtime correction. The original cache identities and bytes stay intact.
    """
    if recorded == current:
        return None
    verified = single_image_runtime_compatibility(model_dir, recorded, current)
    proof = json.loads((Path(model_dir) / "runtime-compatibility.json").read_text())
    if cache_fingerprint not in proof.get("cache_fingerprints", []):
        raise ValueError("Runtime compatibility evidence does not cover this cache")
    return verified


def single_image_runtime_compatibility(model_dir, recorded, current):
    """Verify exact base-image equivalence after the recorded batch-mask fix."""
    if recorded == current:
        return None
    path = Path(model_dir) / "runtime-compatibility.json" if model_dir else None
    if path is None or not path.exists():
        raise ValueError("Cached teacher runtime differs; no compatibility verification")
    proof = json.loads(path.read_text())
    unchanged = lambda identity: {k: v for k, v in identity.items() if k != "runtime_sha256"}
    if (unchanged(recorded) != unchanged(current) or proof.get("before") != recorded
            or proof.get("after") != current or not proof.get("passed")
            or proof.get("purpose") != "single-image-teacher-cache-reuse"
            or proof.get("single_image_max_abs") != 0
            or proof.get("positions") != list(range(10))
            or proof.get("batch_sizes") != [1, 2, 4]):
        raise ValueError("Runtime compatibility evidence does not cover this cache")
    return file_hash(path)


def model_identity(model_dir):
    lock = json.loads((Path(model_dir) / "anima-lock.json").read_text())
    # Verify the original config hash at load, but remove installation paths
    # from the portable identity so identical weights can move pod-to-desktop.
    index = json.loads((Path(model_dir) / "modular_model_index.json").read_text())
    def portable(value):
        if isinstance(value, dict):
            return {k: "$MODEL_ROOT" if k == "pretrained_model_name_or_path" else portable(v)
                    for k, v in value.items()}
        if isinstance(value, list):
            return [portable(v) for v in value]
        return value
    lock["files"]["modular_model_index.json"] = digest(portable(index))
    sources = ["runtime.py", "backends/anima.py", "contracts.py", "particles.py", "vendor/reference.py"]
    if "sampling" in lock:
        sources += ["backends/regular.py", "model_profiles.py"]
    return dict(model=lock["model"], sha256=digest(lock), identity_schema="portable-model-v1",
                environment_sha256=file_hash(ROOT / "configs/anima/requirements.lock"),
                runtime_sha256=digest({name: file_hash(runtime_source(name))
                    for name in sources}))


def verify_environment():
    """Check the pinned dependencies unless the calling worker opts out."""
    if os.environ.get("ANIMA_VERIFY_ENVIRONMENT") == "0":
        return

    from packaging.requirements import Requirement
    lock = ROOT / "configs/anima/requirements.lock"
    for line in lock.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        requirement = Requirement(line)
        dist = importlib.metadata.distribution(requirement.name)
        if requirement.specifier and dist.version not in requirement.specifier:
            raise ValueError(f"Pinned environment mismatch: {requirement.name} {dist.version}")
        if requirement.url and "git+" in requirement.url:
            from urllib.parse import parse_qs, urlsplit
            parsed = urlsplit(requirement.url)
            expected = parsed.path.rsplit("@", 1)[-1]
            subdirectory = parse_qs(parsed.fragment).get("subdirectory", [None])[0]
            source = json.loads(dist.read_text("direct_url.json") or "{}")
            if (source.get("vcs_info", {}).get("commit_id") != expected
                    or source.get("subdirectory") != subdirectory):
                raise ValueError(f"Source revision mismatch: {requirement.name}")

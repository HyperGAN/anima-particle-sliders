"""Separate the committed scripts, this campaign's outputs and the equipped parent study."""

import json
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
POLICY = json.loads((CODE / "policy.json").read_bytes())
# The campaign directory holds this checkout as ``product`` next to its outputs.
ROOT = Path(os.environ.get("ANIMA_POST_TRAINING_ROOT", CODE.parents[2])).resolve()
PARENT_STUDY = Path(os.environ.get("ANIMA_PARENT_STUDY", ROOT.parent / POLICY["parent"]["study"]))
MODEL = os.environ.get("SLIDERS_ANIMA_MODEL") or str(ROOT / "model")


def parent_arm():
    return PARENT_STUDY / POLICY["parent"]["arm"]


def open_runtime(*, training_formulation=None, **options):
    from importlib.metadata import version

    import torch
    from lumen_studio.model_profiles import load_runtime

    comparison = os.environ.get("ANIMA_COMPARISON_ARCHITECTURE")
    from lumen_studio.paired_profile import (
        CYCLE28_FORMULATION, DEFAULT_FORMULATION, JOINT_1600_FORMULATION, LEGACY_FORMULATION,
    )
    formulation = training_formulation or os.environ.get("ANIMA_TRAINING_FORMULATION")
    if comparison or formulation == CYCLE28_FORMULATION:
        from lumen_studio.comparison import ARCHITECTURES
        from lumen_studio.core_source import verify_comparison_core
        if comparison and comparison not in ARCHITECTURES:
            raise ValueError("Unknown Anima comparison architecture")
        verify_comparison_core()
    elif formulation in (DEFAULT_FORMULATION, JOINT_1600_FORMULATION):
        from lumen_studio.core_source import verify_joint_core
        verify_joint_core()
    elif formulation == LEGACY_FORMULATION:
        from lumen_studio.core_source import verify_core
        verify_core()
    elif version("particlegan") != POLICY["pg"]:
        raise RuntimeError(f"Expected ParticleGAN {POLICY['pg']} for this campaign")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 19 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    return load_runtime(MODEL, device="cuda:0", verify=True, **options)

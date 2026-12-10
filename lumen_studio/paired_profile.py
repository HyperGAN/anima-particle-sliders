"""The incumbent recipe for Anima transfer experiments and its measured toy challengers."""
import fcntl
import json
import math
import os
from pathlib import Path
import re

from .contracts import atomic_json

# Fresh studies train the joint2 winner (leaderboard handoff 2026-12-09).
# Studies already bound to the retired soft-min stamp keep it.
DEFAULT_FORMULATION = "particle-joint2-r16-v1"
JOINT_1600_FORMULATION = "particle-joint-1600-v1"
CYCLE28_FORMULATION = "anima-2b-v2"
LEGACY_FORMULATION = "native-field-v1"
SCALAR_RATES = {"caption-scalar-2x": 2, "caption-scalar-4x": 4}

BASE = dict(sigma=.15, width=128, coordinates="absolute")


def study_formulation(root, *, fork=False):
    """Bind ordinary fresh training once for every rate arm in the same study."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    requested = os.environ.get("ANIMA_TRAINING_FORMULATION")
    known = (DEFAULT_FORMULATION, JOINT_1600_FORMULATION, CYCLE28_FORMULATION, LEGACY_FORMULATION)
    if requested is not None and requested not in known:
        raise ValueError("Unknown ordinary Anima training formulation")
    path = root / "training-formulation.json"
    with (root / "training-formulation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            record = json.loads(path.read_text())
            name = record.get("formulation")
            if name not in known or record != {"schema": 1, "formulation": name}:
                raise ValueError("Invalid saved Anima training formulation")
        else:
            # Original ordinary studies issued no formulation receipt. Their
            # FULL, study configuration and inherited RAW belong to the old stack.
            historical = fork or (root / "data-config.json").is_file() or any(root.glob("rates/*/cursor.json"))
            name = LEGACY_FORMULATION if historical else requested or DEFAULT_FORMULATION
        if requested is not None and requested != name:
            raise ValueError("Requested Anima formulation differs from the existing study")
        if not path.is_file():
            atomic_json(path, {"schema": 1, "formulation": name})
        return name


def options(receipt=None):
    if isinstance(receipt, dict) and receipt.get("schema") == "anima-located-transfer-v1":
        from .response_noise import PROFILE, SCALAR_PROFILE
        if (receipt.get("recipe") not in (PROFILE, *SCALAR_RATES) or receipt.get("sigma_rule") != "training-edit-rms"
                or not re.fullmatch("[a-f0-9]{64}", str(receipt.get("toy_decision_sha256", "")))):
            raise ValueError("Unrecognized native response-noise configuration")
        name = receipt["recipe"]
        if name in SCALAR_RATES and (receipt.get("generator_rate_factor") != SCALAR_RATES[name]
                                     or receipt.get("field_gain") != "one-learned-scalar"):
            raise ValueError("Scalar profile differs from the selected toy recipe")
        return dict(generator_profile=SCALAR_PROFILE if name in SCALAR_RATES else PROFILE,
                    paired_spectral_norm=True, response_scale=1.)
    recipe = BASE
    if receipt is not None:
        if (not isinstance(receipt, dict) or receipt.get("schema") != "anima-paired-challenger-v1"
                or not re.fullmatch("[0-9a-f]{64}", str(receipt.get("toy_decision_sha256", "")))):
            raise ValueError("Expected a recipe selected by the paired transfer toy")
        recipe = receipt.get("recipe")
    if (not isinstance(recipe, dict) or set(recipe) != set(BASE) or type(recipe["width"]) is not int or not 1 <= recipe["width"] <= 512
            or type(recipe["sigma"]) not in (int, float) or not math.isfinite(recipe["sigma"])
            or recipe["sigma"] <= 0 or recipe["coordinates"] not in ("absolute", "edit")):
        raise ValueError("Invalid paired transfer recipe")
    return dict(paired_spectral_norm=True, sigma=recipe["sigma"],
                pair_width=recipe["width"], pair_coordinates=recipe["coordinates"])


def fit_rates(rates, receipt):
    """Apply the selected scalar recipe to a fresh rate arm before recording its rates."""
    options(receipt)
    name = receipt.get("recipe") if receipt else None
    if isinstance(name, str) and name in SCALAR_RATES:
        return dict(rates, g=rates["g"] * SCALAR_RATES[name])
    return rates

"""The incumbent recipe for Anima transfer experiments and its measured toy challengers."""
import math
import re

BASE = dict(sigma=.15, width=128, coordinates="absolute")


def options(receipt=None):
    recipe = BASE
    trial = None
    if receipt is not None:
        if (not isinstance(receipt, dict) or receipt.get("schema") not in ("anima-paired-challenger-v1", "anima-paired-challenger-v2")
                or not re.fullmatch("[0-9a-f]{64}", str(receipt.get("toy_decision_sha256", "")))):
            raise ValueError("Expected a recipe selected by the paired transfer toy")
        recipe = receipt.get("recipe")
        if receipt["schema"] == "anima-paired-challenger-v2":
            if not isinstance(recipe,dict) or set(recipe) != {*BASE,"trial"}:
                raise ValueError("Expected the measured paired generator and critic configuration")
            trial = recipe["trial"]
            if trial not in ("baseline","spatial","stabilized","scale","router","time","sequence"):
                raise ValueError("Unknown deployable paired architecture trial")
            recipe = {k:recipe[k] for k in BASE}
    if (not isinstance(recipe, dict) or set(recipe) != set(BASE) or type(recipe["width"]) is not int or not 1 <= recipe["width"] <= 512
            or type(recipe["sigma"]) not in (int, float) or not math.isfinite(recipe["sigma"])
            or recipe["sigma"] <= 0 or recipe["coordinates"] not in ("absolute", "edit")):
        raise ValueError("Invalid paired transfer recipe")
    return dict(paired_spectral_norm=True, sigma=recipe["sigma"],
                pair_width=recipe["width"], pair_coordinates=recipe["coordinates"],
                **({"pair_trial":trial} if trial is not None else {}))

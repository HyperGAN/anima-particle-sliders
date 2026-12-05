"""The incumbent recipe for Anima transfer experiments and its measured toy challengers."""
import math
import re

BASE = dict(sigma=.15, width=128, coordinates="absolute")


def options(receipt=None):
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

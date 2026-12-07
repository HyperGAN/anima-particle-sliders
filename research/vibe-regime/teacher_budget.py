"""Optional teaching data budget for ordinary written-scene Anima training."""

import os

from lumen_studio.study.scene_library import TEACHING
from teacher_selection import LIMIT


def teaching_budget():
    """Return explicit scene and accepted-pair counts, or use the native defaults."""
    scenes = os.environ.get("ANIMA_REGIME_TEACHING_SCENES")
    pairs = os.environ.get("ANIMA_REGIME_TEACHER_PAIRS")
    scenes = int(scenes) if scenes is not None else None
    pairs = int(pairs) if pairs is not None else None
    if scenes is not None or pairs is not None:
        planned = TEACHING if scenes is None else scenes
        required = LIMIT if pairs is None else pairs
        if not (8 <= planned <= 48 and 8 <= required <= min(32, planned)):
            raise ValueError("Use 8–48 initial Anima scenes and 8–32 accepted pairs, up to the scene count")
    return scenes, pairs

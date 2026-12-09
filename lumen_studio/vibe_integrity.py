"""Calibrated single-image integrity gate for unattended Anima training."""

from importlib.resources import files
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from particle_sliders.alpha_tune_jev import _Image
from .study.judge import StudyJudge, decide_each
from particle_sliders.candidate_failure import FileRecord

DEFECTS = {
    "no_readable_image": (
        "Has the render collapsed largely into texture, color, glare or noise, so a recognizable "
        "figure and coherent illustration are missing? A readable fantasy figure or a dim scene is normal."
    ),
    "split_or_duplication": (
        "Does the candidate visibly break into separate panels or repeat the main character "
        "because of an obvious render error?"
    ),
    "broken_structure": (
        "Is there a clear structural rendering failure, such as a duplicated head, fused or "
        "detached body parts, incoherent face or torso, torn geometry, or smeared shapes that "
        "erase structure? Require a specific visible defect. Stylized costumes, sharp armor, "
        "occlusion and cropping are normal."
    ),
}
STRUCTURE_DETAILS = {
    "accidental_parts": (
        "Is a body part obviously duplicated, attached in the wrong place or visibly separated "
        "from the figure by a drawing error? Count only visible evidence."
    ),
    "accidental_face": (
        "Is the visible face plainly malformed by extra eyes, misplaced features or disintegrating "
        "shapes? An intentional mask, stylized shading and expression are valid."
    ),
    "accidental_geometry": (
        "Does an obvious drawing error tear apart or smear the figure's contours so it ceases "
        "to read as a single formed figure? Coherent hair, armor and props can overlap."
    ),
}


SCENE_DEFECTS = dict(DEFECTS, no_readable_image=(
    "Has the render collapsed largely into texture, color, glare or noise, so recognizable forms and a "
    "coherent illustration are missing? A readable landscape, interior, object, animal or group is normal."
), split_or_duplication=(
    "Does an obvious rendering error split the image into disconnected panels or duplicate a view or "
    "subject? People or objects grouped naturally in a single scene are normal."
))
SCENE_DETAILS = dict(STRUCTURE_DETAILS, accidental_geometry=(
    "Does a visible drawing error tear or smear the contours of a subject or object so its form is "
    "structurally incoherent? Coherent groups, overlap, reflections and perspective are normal."
))

WATCHED_PAIR = "watched-scene-structure-pair-v2"
PAIR_STATE = ("Image 1 is the intact starting scene. Inspect image 2 for structural rendering failures. "
              "Use the original to understand the objects, perspective and intentional overlaps.")
PAIR_QUESTIONS = {key: {"type": "noul", "instructions": question} for key, question in {
    "intact": "Does image 2 form a coherent, structurally readable illustration across foreground and "
              "background? Judge geometry, including anatomy where present. Allow stylistic changes.",
    "defect": "Is there a specific, serious rendering failure visible in image 2? Disconnected panels, a "
              "duplicated view or subject, torn or fused forms, or collapse into unreadable texture are "
              "failures. Color, lighting and shadow changes alone are valid.",
}.items()}


def complete_ambiguity(integrity):
    checks = integrity.get("checks")
    return integrity["status"] == "unmeasured" and bool(checks) and all(v is not None for v in checks.values())


def _check(judge, image, defects=DEFECTS, structure_details=STRUCTURE_DETAILS):
    # Every question is measured in its own decision call. A model answering several
    # questions at once can let them contaminate one another; calibration proves the reading.
    def probability(value):
        return value if type(value) in (int, float) and 0 <= value <= 1 else None

    def measured(state, questions):
        return {name: probability(value) for name, value in
                decide_each(judge, (image,), state, questions).items()}

    checks = measured(
        "Inspect the single finished image for visible rendering failures.",
        {
            name: {"type": "noul", "instructions": prompt}
            for name, prompt in defects.items()
        },
    )
    if all(value is None for value in checks.values()):
        return {"status": "unmeasured", "checks": None}
    details = None
    for name, value in list(checks.items()):
        if value is not None and 0.5 <= value < 0.8:
            if name == "broken_structure":
                details = measured(
                    "Inspect the candidate for specific visible drawing errors.",
                    {
                        key: {"type": "noul", "instructions": text}
                        for key, text in structure_details.items()
                    },
                )
                known = [value for value in details.values() if value is not None]
                # One confirmed defect is sufficient; missing details can't certify a pass.
                highest = max(known, default=None)
                checks[name] = highest if highest is not None and (highest >= .8 or len(known) == len(details)) else None
            else:
                checks[name] = measured(
                    "Look at the actual visible structures before deciding.",
                    {name: {"type": "noul", "instructions": defects[name]}},
                )[name]
    known = [p for p in checks.values() if p is not None]
    status = (
        "fail"
        if any(p >= 0.8 for p in known)
        else (
            "pass" if len(known) == len(checks) and max(known) < 0.5 else "unmeasured"
        )
    )
    outcome = {"status": status, "checks": checks}
    if details:
        outcome["structural_details"] = details
    return outcome


class FrameIntegrity:
    def __init__(self, receipts, *, scene=False):
        self.defects = SCENE_DEFECTS if scene else DEFECTS
        self.structure_details = SCENE_DETAILS if scene else STRUCTURE_DETAILS
        self.judge = StudyJudge(Path(receipts), "Anima structural integrity")

    def check(self, image):
        return _check(self.judge, _Image.read(image), self.defects, self.structure_details)

    @staticmethod
    def fixtures():
        directory = files("lumen_studio").joinpath("calibration")
        fixtures = json.loads(directory.joinpath("fixtures.json").read_text())
        for name, fixture in fixtures.items():
            record = FileRecord.from_path(Path(directory.joinpath(fixture["file"])))
            if record.sha256 != fixture["sha256"]:
                raise ValueError(f"Changed calibration fixture {name}")
            yield name, record, fixture["expected"]

    def calibrate(self):
        results = {}
        for name, record, expected in self.fixtures():
            result = self.check(record)
            results[name] = dict(
                sha256=record.sha256, expected=expected, **result
            )
        return dict(
            passed=all(row["status"] == row["expected"] for row in results.values()),
            cases=results,
        )

    def watched_pair(self, off, on):
        values = decide_each(self.judge, (_Image.read(off), _Image.read(on)), PAIR_STATE, PAIR_QUESTIONS)
        if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in values.values()):
            status = "unmeasured"
        elif values["intact"] >= .8 and values["defect"] < .5:
            status = "pass"
        elif values["defect"] >= .8 or values["intact"] < .5:
            status = "fail"
        else:
            status = "ambiguous"
        return dict(protocol=WATCHED_PAIR, status=status, checks=values, off=off.sha256, on=on.sha256)

    def calibrate_watched_pair(self):
        from PIL import Image, ImageEnhance
        fixtures = {name: (record, expected) for name, record, expected in self.fixtures()}
        source = fixtures["coherent"][0]
        # Include a genuinely different but structurally identical image as a positive control.
        with TemporaryDirectory() as directory:
            lighting = Path(directory) / "coherent-dim.png"
            with Image.open(source.path) as image:
                ImageEnhance.Brightness(image.convert("RGB")).enhance(.7).save(lighting)
            fixtures["coherent-dim"] = (FileRecord.from_path(lighting), "pass")
            cases = {name: dict(expected=expected, **self.watched_pair(source, record))
                     for name, (record, expected) in fixtures.items()}
        return dict(protocol=WATCHED_PAIR, cases=cases,
                    passed=all(row["status"] == row["expected"] for row in cases.values()))

"""Optional paired review of Anima's frozen admissions, before building targets."""

import os

from particle_sliders.candidate_failure import FileRecord
from lumen_studio.study import directional_edits as edits
from teacher_selection import qualifies, teacher

from lumen_studio.contracts import atomic_json, file_hash
from lumen_studio.study.outputs import read
from lumen_studio.study.teachers import review_candidates


def review_policy(root, *, frozen=False):
    """Leave unmarked runs untouched and remember an opt-in across continuation."""
    requested = os.environ.get("ANIMA_REGIME_REVIEW_TEACHERS")
    if requested not in (None, "0", "1"):
        raise ValueError("ANIMA_REGIME_REVIEW_TEACHERS must be 0 or 1")
    path = root / "teacher-review-policy.json"
    if not path.is_file() and requested != "1":
        if (root / "teacher-review.json").exists():
            raise ValueError("Missing teacher review policy")
        return None
    if frozen:
        raise ValueError("Teacher review requires an ordinary written-scene run")
    if not path.is_file() and any((root / name).exists() for name in (
            "training-model.json", "spec.json", "prompt-rewrites", "images", "teacher-extension.json",
            "teachers.json", "teacher-rounds.json", "teachers-incomplete.json",
            "teacher-review.json", "targets", "rates", "slider", "result.json", "comparison.json")):
        raise ValueError("Start a fresh run to enable teacher review")
    from particle_sliders_vibe.teacher_review import POLICY

    if path.is_file():
        if requested == "0" or read(path) != {"policy": POLICY}:
            raise ValueError("Teacher review policy changed under this run")
    else:
        atomic_json(path, {"policy": POLICY})
    return POLICY


def review(out, original, scenes, *, replay):
    """Bind every eligible pair. Keep Anima's original slot order even after backfill."""
    from particle_sliders_vibe.teacher_review import Pair

    rows, admitted = original["record"], original["kept"]
    directional = original["selection"].get("edit_policy") == edits.POLICY
    pending = dict(admitted)
    verified = set()
    pairs = []
    for i, row in enumerate(rows):
        scene = row["scene"]
        for j, option in enumerate(row["options"]):
            if not qualifies(option, minimum_score=0, profile=original["selection"].get("teaching_profile"),
                             directional=directional):
                continue
            for ref in (row["neutral"], option["image"]):
                image = FileRecord(**ref)
                if image not in verified:
                    image.verify()
                    verified.add(image)
            candidate = teacher(row, option, scenes)
            kept = pending.get(scene) == candidate
            if kept:
                del pending[scene]
            pairs.append(Pair(i, j, scene, option["boss"], kept, candidate))
    if pending:
        raise ValueError("Missing eligible pair for a previously admitted teacher")

    def images(pair):
        row = rows[pair.row]
        return row["neutral"], row["options"][pair.option]["image"]

    admissions = file_hash(out.root / "teacher-rounds.json")
    selected = review_candidates(
        out, original["vibe"], pairs, images, collector=original["selection"]["protocol"],
        admissions_sha256=admissions,
        replay=replay or (out.root / "targets").exists() or (out.root / "result.json").exists(),
    )
    slots = dict(zip((p.scene for p in pairs if p.kept), selected, strict=True))
    kept = {slots[name].scene: slots[name].teacher for name in admitted}
    if len(kept) != len(admitted):
        raise ValueError("Teacher review must keep one teacher per distinct scene")
    record = [dict(row, chosen=None) for row in rows]
    for pair in selected:
        record[pair.row]["chosen"] = pair.teacher["positive"]
    return dict(original, admitted=admitted, kept=kept, record=record,
                review_sha256=file_hash(out.root / "teacher-review.json"),
                admission_sha256=admissions)

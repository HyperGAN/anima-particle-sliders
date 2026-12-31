"""Additional evidence for edit types where a generic same-scene score is insufficient."""

from pathlib import Path

from particle_sliders.candidate_failure import FileRecord

from lumen_studio.contracts import digest
from lumen_studio.model_profiles import sampling
from lumen_studio.study.outputs import read
from lumen_studio.study.teaching_profiles import GLASSES, WATERCOLOR

MIN_CHECK = .75
EFFECT = {
    GLASSES: ("Assess only a pair of thin circular metal eyeglasses correctly fitted to the visible person's "
              "eyes. Rectangles, tinted lenses, thick rims and stray circles do not qualify."),
    WATERCOLOR: ("Assess the entire view as watercolor. Look for transparent layered washes, feathering, "
                 "pigment granulation and pooling across the subject and surroundings. Give no credit for "
                 "an art object, framed painting or sketchbook inside a scene, opaque paint or a color tint."),
}

# Each value is affirmative. The minimum, never an average, is the gate.
COMMON = {
    "identity": "Are the same subjects present, with the same identity, count, clothing or object details?",
    "framing": "Is the crop, camera distance, viewpoint and position of each subject in the shot unchanged?",
    "background": "Do background landmarks, objects and their spatial relationships stay in place?",
    "clean_view": "Are both images free from overlaid lettering, watermarks, signatures and duplicate views?",
}
CHECKS = {
    GLASSES: {
        **COMMON,
        "pose": "Is the body pose, head angle, expression and gaze stable?",
        "face_size": ("Do both faces occupy the same area at the same location? Compare eye spacing, "
                      "face width and head height relative to the image. Reject a zoom in either direction."),
        "fitted": ("Were the eyes free of eyewear in image 1 and are there now two clear lenses centered "
                   "over the eyes, with a bridge on the nose? Reject floating, misplaced or extra rims."),
        "round_wire": ("Are both rims visibly circular, thin and metallic? Reject sunglasses, thick, "
                       "angular, incomplete or distorted rims."),
    },
    WATERCOLOR: {
        **COMMON,
        "washes": "Does image 2 show distinctly translucent, overlapping washes with visible color diffusion?",
        "pigment": ("Do pooled edges, blooms, wet brush marks or granulation show real watercolor pigment "
                    "behavior? A pastel tint, blur or grain overlay alone fails."),
        "coverage": ("Is the entire scene newly rendered in watercolor, including subject, foreground and "
                     "background all the way to the edges? A small painted region fails."),
        "direct_view": ("Are both views directly of the scene? Reject any sheet, page, sketchbook, easel, "
                        "mount, frame, border, wall display or picture inside a picture."),
    },
}


def questions(profile):
    return {
        name: {"type": "noul", "instructions": instruction}
        for name, instruction in CHECKS[profile].items()
    }


def effect_question(profile):
    return dict(
        state="Rate the requested effect in this single teaching image.",
        questions={"effect": dict(type="noul", instructions=EFFECT[profile] +
                   " Score 0 for absent, 0.25 for uncertain, 0.5 for partial, 0.75 for clear and 1 for unmistakable.")},
    )


PAIR_STATE = (
    "Image 1 is the starting scene and image 2 is a proposed teaching target. "
    "Score each property independently from visible evidence. Use 0 for a failure, 0.5 for partial "
    "or uncertain evidence and 0.75 to 1 only for clear agreement. Ignore intentional changes in medium "
    "when comparing layout and identity."
)


def verdict(profile, scores):
    """Recompute the decision from complete, finite readings, including on resume."""
    if not isinstance(scores, dict) or scores.keys() != CHECKS[profile].keys() or any(
        type(v) not in (float, int) or not 0 <= v <= 1 for v in scores.values()
    ):
        return "unmeasured"
    return next((key for key in CHECKS[profile] if scores[key] < MIN_CHECK), "pass")


def empty_batches(rows, kept, batch_size):
    """Count consecutive measured misses separately for initial and revised captions."""
    misses = [0, 0]
    for row in rows:
        name = row["scene"]
        recipe = int(name.startswith("teaching-extra-"))
        misses[recipe] = 0 if name in kept else misses[recipe] + 1
    return tuple(count >= batch_size for count in misses)


def verify_rounds(runtime, scenes, rows):
    """Check the bindings of saved profiled inputs, including inherited job paths."""
    seen = set()
    for row in rows:
        name = row["scene"]
        scene = scenes.get(name)
        options = [{k: o[k] for k in ("positive", "explicit") if k in o} for o in row["options"]]
        if (not scene or name in seen or row["seed"] != scene["seed"] or row["framing"] != scene["framing"]
                or (options and options != scene["treatments"])):
            raise ValueError("Teacher round differs from its fixed scene")
        seen.add(name)
        baseline = row["baseline"]
        if any(o.get("original") != baseline["effect"] or o.get("off_broken") != baseline["broken"]
               or o.get("headroom") != baseline.get("headroom")
               or o.get("baseline_structure") != baseline["structure"] for o in row["options"]):
            raise ValueError("Saved treatment differs from its OFF reading")
        for prompt, ref in [(scene["neutral"], row["neutral"]),
                            *((o["positive"], o["image"]) for o in row["options"])]:
            image = Path(ref["path"])
            identity = dict(prompt=prompt, seed=scene["seed"], runtime=runtime.identity,
                            size=512, sampler=sampling(runtime).label, raw=None, variation=None, gains=None)
            if (image.name != "image.png" or image.parent.name != digest(identity)
                    or read(image.parent / "render.json") != dict(identity=identity, image=ref)):
                raise ValueError("Saved teacher image differs from its render receipt")
            FileRecord(**ref).verify()

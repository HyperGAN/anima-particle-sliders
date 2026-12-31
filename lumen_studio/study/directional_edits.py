"""Opt-in paired edit contract for newly authored general scenes."""

from decimal import Decimal

from .teaching_profiles import for_phrase

POLICY = "paired-direction-v1"
START = """Write the visible starting state, leaving room to move in the requested direction.
For removal or replacement, show the original item clearly. For addition, leave the intended
site visible and omit the new item. For a change of degree include a range of starting amounts
across scenes, including some intermediate ones. Never put the requested outcome, an editing
instruction or an exclusion in the caption. Name the relevant material or structure for detail
changes. Keep the subject, view and unrelated visual anchors consistent. Keep the part that
will change in its own short clause. Vary settings. Use fully clothed adults for people.
Choose a view that shows what the edit needs. Show real texture or structure for more detail.
Zoom, blur, sharpening, noise or extra props alone do not count as a change in detail."""
MIDPOINT = .5
MIN_DIRECTION = .75
MIN_GAIN = Decimal("0.35")


def enabled(spec):
    writer = spec.get("prompt_writer") or {}
    marker = writer.get("edit_policy")
    if marker not in (None, POLICY):
        raise ValueError("Unsupported scene edit policy")
    if marker == POLICY and writer.get("teaching_profile") != for_phrase(spec["vibe"]):
        raise ValueError("A new grid must retain the requested teaching profile")
    # Fixed profiles have their own effect, control and placement requirements.
    return marker == POLICY and not writer.get("teaching_profile")


def questions(spec, original):
    """Use the same two calls, with both scores bound to each original request."""
    if not enabled(spec):
        return original
    effect = original["effect"]
    pair = original["pair"]
    grades = dict(effect["questions"])
    grades["effect"] = dict(grades["effect"], instructions=(
        "Rate the requested end state in the named area. For a reduction or removal, less of "
        "the named feature means a HIGHER score. For an increase, more means higher. Use 0 for "
        "the opposite end, 0.5 for an intermediate amount, 1 for the clear target at full scope. "
        "Compare texture or real structural detail, ignoring artificial sharpening, blur and noise."
    ))
    grades["headroom"] = dict(type="noul", instructions=(
        "Is this a request to change the degree of an existing property, with clear room to move "
        "further in the requested direction from this image? Score 1 only if both conditions hold. "
        "Score 0 for a discrete addition, removal or replacement or an already satisfied request."
    ))
    checks = dict(pair["questions"])
    checks["matched"] = dict(checks["matched"], instructions=(
        "Are identity, layout, scale, camera, counts, colors and relationships outside the requested "
        "scope preserved? Permit exactly the changes requested, including a requested zoom, movement "
        "or replacement. Penalize any unrelated change, crop or new prop."
    ))
    checks["direction"] = dict(type="noul", instructions=(
        "Compare image 2 directly with image 1. Does it visibly move in the requested direction "
        "at the right location, extent and count? For detail, require actual changes in the target's "
        "surface or structure. Zoom, noise, sharpening, blur or extra objects alone fail. "
        "Score 0 for no change or the reverse, 0.5 for partial, 0.75 for clear and 1 for unmistakable."
    ))
    return dict(original, effect=dict(effect, questions=grades), pair=dict(pair, questions=checks))


def valid(score):
    return type(score) in (int, float) and 0 <= score <= 1


def control(before, headroom, ordinary_limit):
    """Midrange controls require affirmative evidence of a graded, unsatisfied request."""
    return (valid(before) and valid(headroom)
            and (before <= ordinary_limit or before <= MIDPOINT and headroom >= MIN_DIRECTION))


def improves(before, after, direction):
    return (valid(before) and valid(after) and valid(direction) and direction >= MIN_DIRECTION
            and Decimal(str(after)) - Decimal(str(before)) >= MIN_GAIN)


def rank(option):
    """Prefer visible gain that preserves unrelated details, then better scene agreement."""
    return ((option["boss"] - option["original"]) * option["quality"] * option["direction"],
            option["matched"], option["boss"])

"""Fixed-shot recipes for new written scenes. Unmarked saved grids keep their original contract."""

import re

GLASSES = "round-wire-glasses-v1"
WATERCOLOR = "watercolor-v1"
FRAMINGS = {
    GLASSES: ("frontal chest-up portrait", "near-frontal head and shoulders portrait",
              "seated chest-up portrait", "slight three-quarter bust portrait"),
    WATERCOLOR: ("wide landscape", "centered still life", "coastal view", "botanical close view"),
}

BRIEF = {
    GLASSES: (
        "Describe one fully clothed adult in everyday outerwear in each shot. Give them distinct hair, "
        "expression and clothing. Use a frontal or near-frontal pose with both eyes easily visible, "
        "a stable head angle, eye-level camera and simple background landmarks. Describe only the "
        "scene. Omit all comments on eyewear, obstructions, facial accessories and the bridge of the nose, "
        "including exclusions. Do not impose a bare or clear face."
    ),
    WATERCOLOR: (
        "Describe an ordinary landscape, botanical study or still life. Use a simple silhouette, "
        "distinct colors, fixed spatial relationships and a viewpoint. Try a clear horizon, a flowering "
        "branch across the sky or a single centered plant or fruit. Describe the scene from edge to edge. "
        "Omit medium, art materials, framing devices, people, galleries and display surfaces."
    ),
}

# Catch contradictory prompts even if the writer negates the cue. Reject rather
# than removing words from arbitrary free text and changing their meaning.
CONFLICT = {
    GLASSES: re.compile(
        r"\b(?:\w*glasses|eyewear|spectacles?|goggles?|nose[ -]?bridge|bridge of (?:\w+ ){0,2}nose|"
        r"unobstructed|uncovered|unoccluded|unobscured|(?:bare|clear|exposed) (?:face|nose|bridge|eyes)|"
        r"side[ -]profile|full[ -](?:body|length))\b", re.I
    ),
    WATERCOLOR: re.compile(
        r"\b(?:watercolou?rs?|aquarelle|wash(?:es)?|pigments?|papers?|sheets?|canvases|canvas|"
        r"(?:sketch|note|drawing)[ -]?books?|easels?|pages?|frames?|framed|borders?|mats?|"
        r"painting[s]?|illustrations?|painted|brush\w*|gouache|cel[ -]?shaded|gallery)\b", re.I
    ),
}


def for_phrase(vibe):
    name = " ".join(vibe.casefold().split())
    if re.fullmatch(r"round wire[‐‑– -]?frame(?:d)? (?:eye)?glasses", name):
        return GLASSES
    if re.fullmatch(r"watercolou?r(?: painting)?", name):
        return WATERCOLOR
    return None


def configure(writer, vibe):
    profile = for_phrase(vibe)
    if not profile:
        return writer
    # The model writes the scene once. Treatments are composed locally, so the
    # writer cannot change the subject or invent different camera directions.
    writer = dict(writer, teaching_profile=profile)
    writer.pop("neutral_instructions", None)
    if profile == WATERCOLOR:
        writer.pop("training_style", None)
    writer["instructions"] = (
        f"Write neutral starting scenes for {writer['target']}. Use original subjects and locations, "
        "no named artists or characters. " + BRIEF[profile] +
        " Follow each anchor's framing. Write about 25 to 55 words per scene. Return only JSON with "
        "a scenes array of one id and one neutral string per anchor."
    )
    return writer


def profile_of(writer, vibe):
    profile = writer.get("teaching_profile")
    if profile is not None and profile != for_phrase(vibe):
        raise ValueError("Teaching profile does not match this phrase")
    return profile


def frame(rows, profile, offset=0):
    if profile:
        choices = FRAMINGS[profile]
        for i, row in enumerate(rows, offset):
            row["framing"] = choices[i % len(choices)]


def validate_neutral(profile, neutral):
    if CONFLICT[profile].search(" ".join(neutral.split())):
        raise ValueError("Neutral conflicts with the edit. " + BRIEF[profile])


def treatments(profile, neutral, *, revised=False):
    """Keep every scene word, including named colors, pose, framing and background."""
    validate_neutral(profile, neutral)
    if profile == GLASSES:
        cues = (
            ("round glasses, fine silver wire rims and clear lenses",
             "thin circular metal eyeglasses resting on the nose",
             "round eyewear with narrow wire rims over both eyes")
            if revised else
            ("wearing thin round wire-frame eyeglasses",
             "round glasses, thin metal rims, clear lenses",
             "wearing circular wire-rimmed glasses with a slender bridge")
        )
    else:
        cues = (
            ("translucent watercolour, watery brush strokes, bleeding edges, softly granulating pigment, layered washes",
             "loose watercolor wash, watercolor (medium), pigment blooms, translucent wet edges",
             "watercolour, transparent aquarelle painting, pale flowing washes, soft wet brushwork")
            if revised else
            ("watercolor (medium), traditional media, delicate transparent washes of watercolor, wet-in-wet, loose brushwork",
             "watercolor (medium), traditional media, wet-on-wet watercolor, delicate translucent pigment blooms "
             "in all areas, soft diffuse edges",
             "watercolor (medium), watercolor (medium), aquarelle, traditional media, transparent colors, "
             "wet edges and granulating pigment")
        )
    return [dict(positive=f"{neutral}, {cue}") for cue in cues]

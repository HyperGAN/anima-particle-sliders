"""Author additional training scenes while keeping the original panels frozen."""

from functools import partial
from pathlib import Path
import os

from lumen_studio.contracts import atomic_json, digest
from lumen_studio.study.outputs import read
from lumen_studio.study.scene_library import CHARACTER_PROFILE_FRAMINGS
from lumen_studio.study import directional_edits as edits, teaching_profiles as profiles
from lumen_studio.study.scene_prompts import (
    DEFAULT_MODEL, GROUPS, NEUTRAL_GUIDANCE, author_scenes, request_batch, writer_target,
)


def load_extension(root, base):
    path = Path(root) / "teacher-extension.json"
    record = read(path) if path.is_file() else {"base_teaching": base, "batches": []}
    if record["base_teaching"] != base or any(
        batch["sha256"] != digest(batch["scenes"]) for batch in record["batches"]
    ):
        raise ValueError("Additional teacher prompts differ from the saved collection")
    return record


def next_scenes(root, spec, scenes, kept, attempt, limit, extension, provider, profile):
    if extension["batches"] and extension["batches"][-1]["attempt"] == attempt:
        return extension["batches"][-1]["scenes"]

    framings = CHARACTER_PROFILE_FRAMINGS
    anchors = []
    for index in range(min(limit - len(kept), 12)):
        name = f"teaching-extra-{attempt + 1:06d}-{index + 1:02d}"
        seed = int(digest({"vibe": spec["vibe"], "extra_scene": name})[:12], 16)
        anchors.append(dict(id=name, seed=seed, framing=framings[(attempt + index) % len(framings)]))
    writer = spec.get("prompt_writer")
    if writer is None:
        writer = dict(provider="NanoGPT", model=os.environ.get("ANIMA_PROMPT_MODEL") or DEFAULT_MODEL,
                      **writer_target(profile))
        if provider is not None:
            writer.update(provider.writer)
    examples = [
        {"neutral": teacher["neutral"], "positive": teacher["positive"]}
        for teacher in list(kept.values())[:3]
    ]
    teaching_profile = profiles.profile_of(writer, spec["vibe"])
    if teaching_profile:
        profiles.frame(anchors, teaching_profile, offset=attempt)
        revise = (
            "Try simpler, near-frontal adult busts with stable lighting and a quiet background."
            if teaching_profile == profiles.GLASSES else
            "Choose a single large silhouette and broad areas of sky, foliage or water with a fixed horizon."
        )
        writer = dict(writer, revised=True, instructions=writer["instructions"] + "\n" + revise)
    elif edits.enabled(spec):
        writer = dict(writer, instructions=writer["instructions"] + """
Use admitted pairs as examples of edit size while preserving this scene's own unrelated details.
Try distinct subjects and locations. Show every requested change and keep the rest of the view fixed.""")
    elif "neutral_instructions" in writer:
        writer = dict(writer, instructions=writer["instructions"] + """

Use the admitted pairs, when supplied, as examples of edit size and clarity for the fixed scene.""")
    else:
        writer = dict(writer, instructions=writer["instructions"] + """

For a new matched scene, change one visual feature at a time and retain the rest of the caption
word for word. Give each neutral scene a clear focal subject and specific framing. Introduce the
requested effect on the same subject and in the same shot. Use the admitted pairs, when supplied,
as examples of edit size and clarity. Invent distinct subjects and settings for the new pairs.""")
        if NEUTRAL_GUIDANCE not in writer["instructions"]:
            writer["instructions"] += "\n\n" + NEUTRAL_GUIDANCE
    exclusions = [*scenes.values(), *(scene for group in GROUPS[1:] for scene in spec.get(group, []))]
    grid = {group: spec.get(group, []) for group in GROUPS}
    grid.update(vibe=spec["vibe"], teaching=anchors)
    author_scenes(grid, root, writer, partial(request_batch, provider=provider),
                  groups=("teaching",), exclude=exclusions, save_teaching_progress=False,
                  request_context={"admitted_pair_examples": examples} if examples and not teaching_profile else None)
    batch = dict(attempt=attempt, scenes=anchors, sha256=digest(anchors))
    extension["batches"].append(batch)
    atomic_json(Path(root) / "teacher-extension.json", extension)
    return anchors

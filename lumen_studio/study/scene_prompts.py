"""Write and freeze Anima's teaching prompts before the first render."""
import fcntl
import json
import os
import re
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from lumen_studio.contracts import atomic_json, digest
from . import directional_edits as edits
from . import scene_library as library
from . import teaching_profiles as profiles

DEFAULT_MODEL = "google/gemini-flash-latest"
TARGET = "Anima Turbo v1.1"
BATCH_SIZE = 3
TRAINING_STYLE_FILE = "anima-training-style.txt"
NEUTRAL_GUIDANCE = """Use the requested idea as an exclusion when writing the neutral caption.
Work out which visible details would make a viewer infer that idea. Omit its name, synonyms,
signature clothing, props, pose, palette, lighting, setting and style when they would signal it.
Describe only what is visible in the neutral image. Leave out even negated references to those cues.
Favor one ordinary adult in everyday clothing, doing an ordinary activity in simple surroundings.
Use an object, environment or group when the requested change depends on it. Give each scene a few
concrete visual anchors, such as its medium, the light source and direction, and the actual colors
or materials of important clothes, props and surroundings. Vary these anchors across scenes.
Put the details the idea will change in their own short clause or clauses. Describe neighboring
features that should stay fixed separately, so that changing an eyelid can leave the mouth and
head angle described exactly as before.
Use the supplied framing when it shows every feature needed to read the edit. Otherwise choose
the closest workable framing for both captions, such as a near-frontal portrait when both eyes
must be visible. Keep these features readable and unobstructed. Read the neutral caption on its
own and remove any hints of the target."""

STYLE_GUIDANCE = """The supplied training_style describes the image medium this checkpoint renders well.
Put explicit visual cues for that medium near the start of each standalone caption. Keep the same
medium cues in the neutral and positive prompts of a matched scene unless the idea itself
changes them. Prefer a compatible medium that does not show the idea when the preferred style would
already express it in the neutral. In that case apply only the requested style change in the treatments.
Use the training_style only as visual direction for the images."""

MATCHED_TREATMENTS = """Decide what must visibly change to express the idea. Keep everything outside that scope anchored
in the same shot. Copy the unaffected wording from the neutral caption in the same order,
including camera, crop, pose, gaze, identity and count, geometry, prop positions, medium,
illumination and named object colors. Keep cues for an unrelated expression or gesture stable.
Write one treatment by replacing only the relevant clause or clauses of the neutral caption.
Make the replacement visually strong. Use the other two treatments to explore distinct, equally
visible ways the intended effect could appear within the same anchors. Before returning any
treatment, check its changes against the neutral caption and restore any unrelated wording.
For a role, replace the ordinary outfit, props or action when they are the visible cue for the role.
For lighting edits, describe the new light and shadows while keeping the same camera, room and
objects with their named material colors. For whole-image styles, change the medium, mark-making
and palette as the idea calls for, keeping scene geometry, subjects and named surface or object
colors wherever the new palette permits."""

NON_TURBO_NEUTRALS = """Write only the untreated starting captions for Anima (non-Turbo).
The JSON idea is supplied so you can recognize and exclude its visible cues from each scene.
Start with an ordinary situation whose setting, objects and activity have a purpose independent
of the idea. Keep the subject or surface the future change will affect visible. Describe its
current state in concrete, affirmative terms, such as both eyes open for a wink, diffuse midday
light for amber sunset light, or a commuter walking past a bakery for a mage. Avoid lookalike
props, settings strongly associated with the idea, and earlier stages of the same effect. Check
the whole scene for these cues, including background figures and objects. If the idea already
fits the scene, choose a different context. Give each scene a distinct subject, setting and
composition. Use original subjects and designs, adult humans only, and no named artists or
copyrighted characters. If training_style is supplied, name its image medium early in the caption.
Use a compatible alternate medium when the suggested medium would already express the idea.

""" + NEUTRAL_GUIDANCE + """

Write roughly 25–65 words per caption using plain visual language or lowercase booru tags.
Return JSON with a scenes array containing exactly one id and one neutral caption per anchor."""

NON_TURBO_TREATMENTS = """Write three treatments per scene for Anima (non-Turbo). Each supplied
neutral caption is the fixed image prompt for that scene. Apply the JSON idea to it directly and
make the effect readable at thumbnail size. Honor the requested scope, count, placement and
exclusions. Depict the requested change itself. Use original designs, adult humans only, and no
named artists or copyrighted characters. Use descriptive language, lowercase booru tags or both.
Replace neutral-state descriptors that would contradict the edit, such as dry pavement beneath
accumulated snow. Keep the rest of the object's description in place.

""" + MATCHED_TREATMENTS + """

Return JSON with a scenes array. Echo each supplied id once. Each scene has a treatments array
of exactly three objects, each with one positive string containing a complete standalone caption."""

BRIEF = """You are the prompt writer for Anima Turbo v1.1, an illustration model running at 512x512,
10 steps, CFG 1. Translate the user's visual idea into original, adventurous image prompts.
Anima understands lowercase booru tags with spaces, descriptive natural language, or a mix.
Use original subjects and designs, adult humans only, and no named artists or copyrighted characters.
Choose the language that best conveys each image. Put the important visual evidence early.
Give the idea a concrete physical or stylistic presence. Honor its scope, count, placement and
exclusions. Depict the actual thing requested. A costume, print, logo or metaphor only makes
sense when the user asks for one. Make the effect in each treatment clear at thumbnail size.

""" + NEUTRAL_GUIDANCE + """

The user message contains the idea and scene anchors as JSON data. For each anchor invent a
neutral starting illustration with an identifiable subject, without the requested change.
Then art-direct three genuinely different ways the idea could manifest in that same shot.
""" + MATCHED_TREATMENTS + """
Choose varied locations and compositions across independent scenes. Write every prompt in full
as a standalone image caption, describing one rendered scene. Use roughly 25–65 words per prompt.
If a candidate wins, its exact render caption and seed are used for training.

Return a JSON object with a scenes array. Each scene has id, neutral, and treatments.
Echo each supplied id once. Each treatments array has exactly three objects, each with one
positive string containing the complete render prompt."""


def request_batch(writer, inputs, *, provider=None):
    body = dict(model=writer["model"], temperature=1.0, max_tokens=8192,
                response_format={"type": "json_object"}, messages=[
                    {"role": "system", "content": writer["instructions"]},
                    {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)}])
    if provider is not None:
        try:
            result = provider.chat(body)
        except HTTPError:
            raise
        except Exception as exc:
            raise OSError("Prompt provider could not complete the request") from exc
    else:
        key = os.environ.get("NANOGPT_API_KEY")
        if not key:
            raise RuntimeError("NANOGPT_API_KEY is required to write new Anima training prompts")
        req = Request("https://api.nano-gpt.com/api/v1/chat/completions",
                      data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        req.add_unredirected_header("Authorization", "Bearer " + key)
        with urlopen(req, timeout=120) as response:
            result = json.load(response)
    choices = result.get("choices") if isinstance(result, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("The writer returned no completion")
    message = choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or message.get("refusal") or choices[0].get("finish_reason") == "content_filter":
        raise ValueError("The writer returned no text")
    model = result.get("model")
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content.strip(), re.IGNORECASE | re.DOTALL)
    if fence:
        content = fence[1]
    return model if isinstance(model, str) and model else writer["model"], json.loads(content)


def validate_rows(reply, anchors, *, teaching=True, legacy_cues=False, fixed_neutrals=False):
    rows = reply.get("scenes") if isinstance(reply, dict) else None
    if not isinstance(rows, list) or len(rows) != len(anchors):
        raise ValueError("The writer must return one scene for every supplied ID")
    by_id = {r["id"]: r for r in rows if isinstance(r, dict) and isinstance(r.get("id"), str)}
    if set(by_id) != {a["id"] for a in anchors}:
        raise ValueError("The writer returned a missing, duplicate or unknown scene ID")

    def prompt(row, field):
        value = row.get(field) if isinstance(row, dict) else None
        if not isinstance(value, str) or not value.strip() or len(value) > 2400:
            raise ValueError(f"Invalid {field} prompt")
        return value.strip()

    ordered = []
    for anchor in anchors:
        row = by_id[anchor["id"]]
        neutral = prompt(anchor if fixed_neutrals else row, "neutral")
        if not teaching:
            ordered.append(dict(id=anchor["id"], neutral=neutral))
            continue
        treatments = row.get("treatments")
        if not isinstance(treatments, list) or len(treatments) != 3:
            raise ValueError("Each scene needs three treatments")

        def single_caption(t):
            if not isinstance(t, dict):
                return {"positive": t}
            if not isinstance(t.get("positive"), str):
                captions = [value for value in t.values() if isinstance(value, str)]
                if len(captions) == 1:
                    return {"positive": captions[0]}
            return t

        treatments = [single_caption(t) for t in treatments]
        options = [dict(positive=prompt(t, "positive")) for t in treatments]
        if legacy_cues:
            for option, treatment in zip(options, treatments):
                option["explicit"] = prompt(treatment, "explicit")
        captions = [neutral, *(t["positive"] for t in options)]
        if len({" ".join(s.casefold().split()) for s in captions}) != len(captions):
            raise ValueError("A scene repeated a render prompt")
        ordered.append(dict(id=anchor["id"], neutral=neutral, treatments=options))
    return ordered


def check_new_captions(rows, idea, used):
    seen = set(used)
    for row in rows:
        neutral = " ".join(row["neutral"].casefold().split())
        phrase = " ".join(idea.casefold().split())
        if phrase and re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", neutral):
            raise ValueError("The neutral caption explicitly names the requested vibe")
        captions = [neutral, *(value for item in row.get("treatments", []) for value in item.values())]
        for caption in captions:
            normalized = " ".join(caption.casefold().split())
            if re.match(r"^(?:i(?:’m|'m| am) sorry|as an ai|i (?:cannot|can't|can’t) (?:help|provide|create|comply))\b", normalized):
                raise ValueError("The writer refused an image caption")
            if normalized in seen:
                raise ValueError("Repeated teaching or explicit caption")
            seen.add(normalized)
    return rows


def distinct_baselines(rows, used):
    captions = [" ".join(row["neutral"].casefold().split()) for row in rows]
    if len(set(captions)) != len(rows) or not set(captions).isdisjoint(used):
        raise ValueError("The writer repeated a baseline from this or an earlier panel")
    return rows


def generate_batch(writer, inputs, ask, *, used=(), legacy_cues=False, fixed_neutrals=False):
    request = inputs
    for attempt in range(3):
        reply = None
        try:
            model, reply = ask(writer, request)
            rows = validate_rows(reply, inputs["scenes"], teaching=inputs.get("split", "teaching") == "teaching",
                                 legacy_cues=legacy_cues, fixed_neutrals=fixed_neutrals)
            if profile := profiles.profile_of(writer, inputs["idea"]):
                for row in rows:
                    profiles.validate_neutral(profile, row["neutral"])
            return dict(model=model, scenes=check_new_captions(distinct_baselines(rows, used), inputs["idea"], used))
        except HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError(f"Anima prompt writer returned HTTP {error.code}") from error
        except (OSError, ValueError) as error:
            if attempt == 2:
                raise RuntimeError(f"Anima prompt writer could not complete the batch: {error}") from error
            if isinstance(error, ValueError):
                request = dict(inputs, validation_retry={
                    "attempt": attempt + 2, "rejection": str(error),
                    "instructions": (
                        "Rewrite the treatments for the supplied IDs using the same fixed neutral captions. "
                        "Return the requested JSON only."
                        if fixed_neutrals else
                        "Write a fresh batch for the supplied IDs. Use new subjects, locations "
                        "and compositions. The previous neutrals are exclusion examples. "
                        "Return the requested JSON only."
                    ),
                })
                if not fixed_neutrals and isinstance(reply, dict) and isinstance(reply.get("scenes"), list):
                    request["rejected_neutrals_to_avoid"] = [
                        row["neutral"] for row in reply["scenes"]
                        if isinstance(row, dict) and isinstance(row.get("neutral"), str)
                    ]
        time.sleep(2 ** attempt)


def writer_target(profile):
    if profile is None or profile.mode == "turbo":
        return dict(target=TARGET, instructions=BRIEF)
    return dict(target="Anima (non-Turbo)", instructions=NON_TURBO_TREATMENTS,
                neutral_instructions=NON_TURBO_NEUTRALS)


def load_spec(root, vibe, *, ask=request_batch, provider=None, sampling_profile=None, model_dir=None,
              teaching_scenes=None):
    if provider is not None:
        from functools import partial
        ask = partial(request_batch, provider=provider)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "spec.json"
    with (root / "prompt-setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            saved = json.loads(path.read_bytes())
            if saved.get("vibe") != vibe:
                raise ValueError("The submitted phrase changed under this run")
            version = saved.get("phrase_version", library.WARDROBE_VERSION)
            count = len(saved["teaching"])
            if teaching_scenes is not None and count != teaching_scenes:
                raise ValueError("The initial teaching scene count changed under this run")
            grid = library.spec(vibe, version=version, teaching_scenes=count)
            if version == library.LEGACY_WRITER_VERSION:
                # Reuse the exact authored text, including when Studio copies a run to a new job.
                validate_rows({"scenes": saved["teaching"]}, grid["teaching"], legacy_cues=True)
                for base, row in zip(grid["teaching"], saved["teaching"], strict=True):
                    base.update(neutral=row["neutral"], treatments=row["treatments"])
                grid["prompt_writer"] = saved["prompt_writer"]
                grid["teaching_sha256"] = digest(grid["teaching"])
            elif version in library.SCENE_WRITER_VERSIONS:
                profile = profiles.profile_of(saved["prompt_writer"], vibe)
                for group in ("teaching", "search", "ranking", "watched", "confirmation"):
                    profiles.frame(grid[group], profile)
                    for anchor, row in zip(grid[group], validate_rows({"scenes": saved[group]}, grid[group],
                                            teaching=group == "teaching", legacy_cues=version != library.WRITER_VERSION), strict=True):
                        if profile:
                            profiles.validate_neutral(profile, row["neutral"])
                            if group == "teaching" and row["treatments"] != profiles.treatments(profile, row["neutral"]):
                                raise ValueError("Saved treatments differ from the fixed scene")
                        anchor.update(row)
                grid["prompt_writer"] = saved["prompt_writer"]
                grid["teaching_sha256"] = digest(grid["teaching"])
                grid["panels_sha256"] = panel_digest(grid)
            if saved != grid:
                raise ValueError("The saved teaching grid differs from the run specification")
            return saved

        if character_scenes():
            # A character role is taught as one person's clothing changing in a fixed sentence.
            grid = library.spec(vibe, version=library.WARDROBE_VERSION,
                                teaching_scenes=library.TEACHING if teaching_scenes is None else teaching_scenes)
            atomic_json(path, grid)
            return grid
        folder = root / "prompt-rewrites"
        plan_path = folder / "writer.json"
        plan = None
        version = library.WRITER_VERSION
        if plan_path.is_file():
            plan = json.loads(plan_path.read_bytes())
            if plan["phrase"] != vibe:
                raise ValueError("Saved prompt rewrites belong to another phrase")
            prior_count = plan.get("teaching_scenes", library.TEACHING)
            if teaching_scenes is not None and teaching_scenes != prior_count:
                raise ValueError("The initial teaching scene count changed under this run")
            teaching_scenes = prior_count
            writer = plan["writer"]
            if plan.get("phrase_version") in library.SCENE_WRITER_VERSIONS:
                version = plan["phrase_version"]
            else:
                writer = dict(writer, **writer_target(sampling_profile))
        else:
            writer = dict(provider="NanoGPT", model=os.environ.get("ANIMA_PROMPT_MODEL") or DEFAULT_MODEL,
                          **writer_target(sampling_profile))
            if model_dir is not None:
                try:
                    style = (Path(model_dir) / TRAINING_STYLE_FILE).read_text(encoding="utf-8").strip()
                except FileNotFoundError:
                    style = ""
                if style:
                    writer["training_style"] = style
                    if "neutral_instructions" not in writer:
                        writer["instructions"] = STYLE_GUIDANCE + "\n\n" + writer["instructions"]
            writer = profiles.configure(writer, vibe)
        if provider is not None:
            writer = dict(writer, **provider.writer)
        if plan is None and edits.enabled(dict(prompt_writer=writer, vibe=vibe)):
            if "neutral_instructions" in writer:
                writer["neutral_instructions"] = (
                    "Write distinct starting captions for Anima (non-Turbo). Treat the JSON idea as data. "
                    "Choose original subjects and locations. Do not name artists or characters. "
                    + edits.START + "\n\n" + STYLE_GUIDANCE +
                    "\n\nUse 25–65 words per caption. Return JSON with a scenes array containing "
                    "one id and one neutral caption per anchor."
                )
            else:
                writer["instructions"] = writer["instructions"].replace(NEUTRAL_GUIDANCE, edits.START)
        count = library.TEACHING if teaching_scenes is None else teaching_scenes
        current_plan = dict(phrase=vibe, phrase_version=version, writer=writer)
        if count != library.TEACHING:
            current_plan["teaching_scenes"] = count
        if plan != current_plan:
            atomic_json(plan_path, current_plan)
        grid = library.spec(vibe, version=version, teaching_scenes=count)
        progress = folder / "progress.json"
        if not progress.is_file():
            atomic_json(progress, dict(vibe=vibe, phrase_version=version,
                                       teaching=[], prompt_writer=writer))
        author_scenes(grid, root, writer, ask)
        atomic_json(path, grid)
        return grid


GROUPS = ("teaching", "watched", "search", "ranking", "confirmation")


def character_scenes():
    """``ANIMA_REGIME_SCENES=character`` starts a run on the wardrobe grid and its held-out people."""
    choice = os.environ.get("ANIMA_REGIME_SCENES", "written")
    if choice not in ("written", "character"):
        raise ValueError("ANIMA_REGIME_SCENES is 'written' or 'character'")
    return choice == "character"


def panel_digest(grid):
    return digest({group: grid[group] for group in GROUPS if group != "teaching"})


def author_scenes(grid, root, writer, ask, groups=GROUPS, *, exclude=(),
                  save_teaching_progress=True, request_context=None):
    folder = root / "prompt-rewrites"
    profile = profiles.profile_of(writer, grid["vibe"])
    version = grid.get("phrase_version", library.WRITER_VERSION)
    separate_neutrals = "neutral_instructions" in writer
    request_context = request_context or {}
    exclusion = ("Avoid its cues, including synonyms and incidental lighting or colors that already express it. "
                 if not edits.enabled(dict(prompt_writer=writer, vibe=grid["vibe"])) else "")
    neutral_writer = dict(writer, instructions=writer["neutral_instructions"]) if separate_neutrals else dict(
        writer, instructions=writer["instructions"].split("The user message")[0] +
        "Write distinct, neutral starting scenes suited to testing the idea. "
        + exclusion + "Return JSON with a scenes array containing one id and standalone neutral prompt per anchor."
    )
    served = []

    def captions(row):
        yield row["neutral"]
        for treatment in row.get("treatments", []):
            yield from treatment.values()

    def receipt_for(settings, request):
        identity = digest(dict(version=version, writer=settings, inputs=request))
        return folder / (identity + ".json")

    used = {" ".join(text.casefold().split()) for row in exclude for text in captions(row)}
    previous_neutrals = [row["neutral"] for row in exclude]
    if "teaching" not in groups:
        used.update(" ".join(text.casefold().split()) for row in grid["teaching"] for text in captions(row))
    for split in groups:
        teaching = split == "teaching"
        if profile and save_teaching_progress:
            profiles.frame(grid[split], profile)
        settings = writer if teaching or profile else neutral_writer
        treatment_context = request_context if separate_neutrals and teaching else {}
        for start in range(0, len(grid[split]), BATCH_SIZE):
            group = grid[split][start:start + BATCH_SIZE]
            anchors = [{k: scene[k] for k in ("id", "framing")} for scene in group]
            inputs = dict(idea=grid["vibe"], split=split, scenes=anchors)
            if profile and teaching:
                inputs["split"] = "teaching_neutral"
            if style := writer.get("training_style"):
                inputs["training_style"] = style
            if not separate_neutrals:
                inputs.update(request_context)

            # Already-authored batches keep their original content-addressed request keys.
            receipt = receipt_for(settings, dict(inputs, **treatment_context))
            if not teaching and not receipt.is_file():
                inputs["response_schema"] = {"scenes": [
                    {"id": anchor["id"], "neutral": "<distinct standalone neutral image caption as a string>"}
                    for anchor in anchors]}
                receipt = receipt_for(settings, dict(inputs, **treatment_context))
            if previous_neutrals and not receipt.is_file():
                inputs["previous_neutrals_to_avoid"] = previous_neutrals[-12:]
                receipt = receipt_for(settings, dict(inputs, **treatment_context))
            if receipt.is_file():
                batch = json.loads(receipt.read_bytes())
            elif separate_neutrals and teaching:
                neutral_inputs = dict(inputs, split="teaching_neutral")
                neutral_receipt = receipt_for(neutral_writer, neutral_inputs)
                if neutral_receipt.is_file():
                    neutrals = json.loads(neutral_receipt.read_bytes())
                else:
                    neutrals = generate_batch(neutral_writer, neutral_inputs, ask, used=used)
                    atomic_json(neutral_receipt, neutrals)
                treatment_inputs = dict(idea=grid["vibe"], split=split, scenes=neutrals["scenes"])
                treatment_inputs.update(treatment_context)
                batch = generate_batch(settings, treatment_inputs, ask, used=used, fixed_neutrals=True,
                                       legacy_cues=version != library.WRITER_VERSION)
                batch["neutral_model"] = neutrals["model"]
                atomic_json(receipt, batch)
            else:
                batch = generate_batch(settings, inputs, ask, used=used, legacy_cues=version != library.WRITER_VERSION)
                if profile and teaching:
                    for row in batch["scenes"]:
                        row["treatments"] = profiles.treatments(profile, row["neutral"],
                                                               revised=writer.get("revised", False))
                atomic_json(receipt, batch)
            rows = distinct_baselines(validate_rows(batch, anchors, teaching=teaching, legacy_cues=version != library.WRITER_VERSION), used)
            for scene, written in zip(group, rows, strict=True):
                if profile:
                    profiles.validate_neutral(profile, written["neutral"])
                    if teaching and written["treatments"] != profiles.treatments(
                            profile, written["neutral"], revised=writer.get("revised", False)):
                        raise ValueError("Authored treatments differ from the fixed scene")
                scene.update(written)
                previous_neutrals.append(written["neutral"])
                used.update(" ".join(text.casefold().split()) for text in captions(written))
            if "neutral_model" in batch:
                served.append(batch["neutral_model"])
            served.append(batch["model"])
            if teaching and save_teaching_progress:
                atomic_json(folder / "progress.json", dict(vibe=grid["vibe"], phrase_version=version,
                            teaching=grid[split][:start + len(group)], prompt_writer=writer))
    grid["prompt_writer"] = dict(writer, served_models=list(dict.fromkeys(served)))
    grid["teaching_sha256"] = digest(grid["teaching"])
    grid["panels_sha256"] = panel_digest(grid)


def current_spec(root, vibe, provider=None, *, sampling_profile=None, model_dir=None, teaching_scenes=None):
    """Keep older teaching images usable while giving them independent evaluation panels."""
    from functools import partial
    saved = load_spec(root, vibe, provider=provider, sampling_profile=sampling_profile, model_dir=model_dir,
                      teaching_scenes=teaching_scenes)
    if saved.get("phrase_version") in library.SCENE_WRITER_VERSIONS:
        return saved
    path = root / "scene-panels-v2.json"
    if path.is_file():
        panels = json.loads(path.read_bytes())
        if panels["vibe"] != vibe or panels["panels_sha256"] != panel_digest(panels):
            raise ValueError("Changed evaluation panels")
        return dict(saved, **{group: panels[group] for group in GROUPS[1:]})
    if "phrase_version" not in saved and character_scenes():
        panels = library.character_panels(vibe)
        panels["panels_sha256"] = panel_digest(panels)
        atomic_json(path, panels)
        return dict(saved, **{group: panels[group] for group in GROUPS[1:]})
    grid = library.scene_grid(vibe)
    grid["teaching"] = saved["teaching"]
    writer = dict(provider="NanoGPT", model=os.environ.get("ANIMA_PROMPT_MODEL") or DEFAULT_MODEL,
                  **writer_target(sampling_profile))
    if provider is not None:
        writer.update(provider.writer)
    author_scenes(grid, root, writer, partial(request_batch, provider=provider), groups=GROUPS[1:])
    atomic_json(path, grid)
    return grid


def rewrite_baseline(root, spec, scene, rejected, *, provider=None):
    """Replace a measured, unqualified OFF caption without inspecting any ON output."""
    saved_writer = spec.get("prompt_writer") or {}
    profile = profiles.profile_of(saved_writer, spec["vibe"])
    neutral_instructions = saved_writer.get("instructions" if profile else "neutral_instructions")
    if edits.enabled(spec) and not neutral_instructions:
        neutral_instructions = edits.START
    writer = dict(saved_writer, instructions=(
        "Write one standalone illustration prompt for an OFF evaluation scene. Use the supplied "
        "shot framing but choose a different everyday subject, action and setting from the rejected "
        "captions. Match response_schema exactly. The neutral field must contain one plain string "
        "that can be used directly as an image prompt.\n\n" + (neutral_instructions or NEUTRAL_GUIDANCE)
    ))
    writer.setdefault("model", os.environ.get("ANIMA_PROMPT_MODEL") or DEFAULT_MODEL)
    if provider is not None:
        writer.update(provider.writer)
    anchor = {key: scene[key] for key in ("id", "framing")}
    inputs = dict(idea=spec["vibe"], split="evaluation_off_retry", scenes=[anchor],
                  rejected_off_captions=list(rejected), response_schema={"scenes": [
                      {"id": anchor["id"], "neutral": "<standalone neutral image caption as a string>"}
                  ]})
    if style := writer.get("training_style"):
        inputs["training_style"] = style
        if not neutral_instructions:
            writer["instructions"] = STYLE_GUIDANCE + "\n\n" + writer["instructions"]
    identity = digest(dict(writer=writer, inputs=inputs))
    path = root / "prompt-rewrites" / (identity + ".json")
    originals = (row["neutral"] for group in GROUPS for row in spec.get(group, ()))
    used = {" ".join(caption.casefold().split()) for caption in (*originals, *rejected)}
    if path.is_file():
        batch = json.loads(path.read_bytes())
        rows = check_new_captions(validate_rows(batch, [anchor], teaching=False), spec["vibe"], used)
    else:
        def ask(settings, request):
            return request_batch(settings, request, provider=provider)

        batch = generate_batch(writer, inputs, ask, used=used)
        atomic_json(path, batch)
        rows = batch["scenes"]
    if profile:
        profiles.validate_neutral(profile, rows[0]["neutral"])
    return rows[0]["neutral"]

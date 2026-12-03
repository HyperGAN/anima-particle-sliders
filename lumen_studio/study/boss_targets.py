"""Apply the measured Final Boss field recipe to a pinned set of matched teaching images."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from ..cache import TargetCache, save_tensor_file
from ..model_profiles import sampling
from ..contracts import atomic_json, digest, file_hash


BLENDED_SCENE_METHOD = "whole-scene-all-cues-v1"
BLENDED_SCENE_LAYOUT = "vibe/" + BLENDED_SCENE_METHOD
SCENE_METHOD = "winning-prompt-v1"
SCENE_LAYOUT = "vibe/" + SCENE_METHOD


def subject_matte(path, shape, device):
    with Image.open(path) as image:
        values = np.asarray(image.convert("L"), dtype=np.float32).copy() / 255
    matte = torch.as_tensor(values, device=device)[None, None]
    return torch.nn.functional.interpolate(matte, size=shape, mode="area").unsqueeze(2)


def edited_target(neutral, positive, weight, cue_mix, explicit=None, alternate=None, reference=None):
    """``reference`` is the weight whose norm sets the scale, when it is not ``weight`` itself."""
    residual = positive - neutral
    mixed = residual
    if explicit is not None:
        direction = explicit - neutral
        if alternate is not None:
            direction = (direction + (alternate - neutral)) * 0.5
        mixed = residual.lerp(direction, cue_mix)
    weighted = mixed * weight
    norm = (weighted if reference is None else mixed * reference).norm()
    if not torch.isfinite(norm) or norm.item() <= 1e-10:
        raise ValueError("Degenerate weighted teacher contrast")
    return neutral + weighted * (residual.norm() / norm)


def field_context(runtime, recipe, directory, row, shape):
    selected = row["selection"]
    entry = recipe["rows"].get(selected["positive"]["output"]["sha256"])
    if (
        entry is None
        or entry["neutral_sha256"] != selected["neutral"]["output"]["sha256"]
    ):
        raise ValueError("The target recipe does not match the selected image pair")
    if recipe.get("method") == SCENE_METHOD:
        return None, None, None, recipe.get("edit_scale")
    if recipe.get("method") == BLENDED_SCENE_METHOD:
        return None, runtime.encode(entry["explicit"]), None, recipe.get("edit_scale")
    path = directory / entry["matte"]
    if (
        Path(entry["matte"]).name != entry["matte"]
        or file_hash(path) != entry["matte_sha256"]
    ):
        raise ValueError("Final Boss foreground matte differs from the bound recipe")
    matte = subject_matte(path, shape, runtime.device)
    weight, reference = 0.45 + 0.55 * matte, None
    floor = recipe.get("background")
    if floor is not None:
        # The character keeps the target it has at the 0.45 floor. Only the surroundings change.
        if not 0 <= floor <= 0.45:
            raise ValueError("A background floor lies in [0, 0.45]")
        # ``dose`` scales the whole edit, so the trained strength of 1 can be the working strength.
        weight, reference = (floor + (1 - floor) * matte) * recipe.get("dose", 1.0), weight
    return weight, runtime.encode(entry["explicit"]), reference, None


def target_field(runtime, record, neutral, positive, context):
    weight, embedding, reference, edit_scale = context
    cue = None
    if embedding is not None and (
        weight is None or record.get("step_index", record["position"]) * 10 >= 7 * sampling(runtime).steps
    ):
        cue = runtime.predict(
            record["latent"].to(runtime.device), record["timestep"], embedding
        )
    if weight is None:
        target = positive if cue is None else positive.lerp(cue, 0.35)
        if edit_scale is None:
            return target
        # Guidance multiplies the conditional edit by CFG when the path is sampled, so the raw
        # edit is that much smaller than the one the picture shows. Teach it at the sampled size.
        return neutral + (target - neutral) * edit_scale
    return edited_target(neutral, positive, weight, 0.35, explicit=cue, reference=reference)


@torch.no_grad()
def prepare_boss_targets(runtime, source, destination, recipe_path):
    recipe = json.loads(recipe_path.read_text())
    source_identity = source.index["identity"]
    if (
        recipe["method"] != "late-cues-v1"
        or source_identity["model"] != runtime.identity
        or source_identity["layout"]
        != "both-trajectories/all-positions/full-velocity/shared-state-v1"
    ):
        raise ValueError("The Final Boss teacher recipe or native runtime differs")
    identity = dict(
        source.index["identity"],
        layout="final-boss/late-cues-v1",
        source_cache=source.index["fingerprint"],
        field_recipe=recipe,
    )
    fingerprint = digest(identity)
    if destination.exists():
        cache = TargetCache(destination, verify=True)
        if cache.index["identity"] != identity:
            raise ValueError(
                "Existing Final Boss targets differ from this source cache or recipe"
            )
        return cache
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp, runtime.mixer.scales({}):
        staged = Path(tmp) / "targets"
        staged.mkdir()
        shards = []
        for shard in source.index["shards"]:
            data = torch.load(
                source.directory / shard["path"], map_location="cpu", weights_only=True
            )
            row, records = data["row"], data["records"]
            context = field_context(
                runtime,
                recipe,
                recipe_path.parent,
                row,
                records[0]["latent"].shape[-2:],
            )
            entry = recipe["rows"][row["selection"]["positive"]["output"]["sha256"]]
            (staged / entry["matte"]).write_bytes(
                (recipe_path.parent / entry["matte"]).read_bytes()
            )
            for record in records:
                record["positive"] = target_field(
                    runtime,
                    record,
                    record["neutral"].to(runtime.device),
                    record["positive"].to(runtime.device),
                    context,
                ).cpu()
            data["fingerprint"] = fingerprint
            output = staged / shard["path"]
            save_tensor_file(output, data)
            shards.append(dict(shard, sha256=file_hash(output)))
        atomic_json(
            staged / "index.json",
            dict(
                identity=identity,
                input_fingerprint=fingerprint,
                shards=shards,
                fingerprint=digest(dict(input=fingerprint, shards=shards)),
            ),
        )
        staged.rename(destination)
    return TargetCache(destination, verify=True)


@torch.no_grad()
def teacher_records(runtime, neutral, positive, seed, *, resolution=512):
    """Both frozen teachers at every state of both native trajectories for one scene."""
    records, first = [], None
    initial = runtime.noise(seed, resolution, resolution)
    profile = sampling(runtime)
    for trajectory in ("neutral", "positive"):
        latent = initial.clone()
        scheduler = runtime.scheduler(profile.steps)
        for index, timestep in enumerate(scheduler.timesteps):
            if trajectory == "positive" and index == 0:
                vn, vp = first
            else:
                vn = runtime.predict(latent, timestep, neutral)
                vp = runtime.predict(latent, timestep, positive)
            if first is None:
                first = vn, vp
            records.append(
                dict(
                    position=index,
                    timestep=float(timestep),
                    trajectory=trajectory,
                    latent=latent.cpu().clone(),
                    neutral=vn.cpu(),
                    positive=vp.cpu(),
                )
            )
            if profile.mode == "non-turbo":
                # The stock critic encodes path progress as position / 9. Keep
                # its input in [0, 1] while retaining every native step index.
                records[-1].update(step_index=index, position=9 * index / (profile.steps - 1))
            latent = runtime.step(
                scheduler, vn if trajectory == "neutral" else vp, timestep, latent
            )
    return records


@torch.no_grad()
def replace_boss_teachers(runtime, parent, destination, replacements):
    """Derive a late-cues cache in which chosen scenes learn from another Boss teacher.

    ``replacements`` maps a scene id to its new ``positive`` prompt, ``explicit`` cue
    prompt and the selected teacher image record ``selected``. The neutral prompt,
    seed, foreground matte, row order and field recipe stay those of the parent, so
    both caches expose every scene equally. Each unchanged scene is regenerated
    through the same code and must equal the parent tensors before anything is written.
    """
    identity = parent.index["identity"]
    recipe = json.loads(json.dumps(identity["field_recipe"]))
    scenes = [shard["row"] for shard in parent.index["shards"]]
    if (
        identity["layout"] != "final-boss/late-cues-v1"
        or identity["model"] != runtime.identity
        or not replacements
        or not set(replacements) < set(scenes)
        or len(set(scenes)) != len(scenes)
    ):
        raise ValueError(
            "Replace some, not all, scenes of a late-cues cache for this runtime"
        )
    loaded, changed = {}, {}
    for shard in parent.index["shards"]:
        data = torch.load(
            parent.directory / shard["path"], map_location="cpu", weights_only=True
        )
        loaded[shard["row"]] = data
        new = replacements.get(shard["row"])
        if new is None:
            continue
        row = data["row"]
        previous = row["selection"]["positive"]
        entry = recipe["rows"].pop(previous["output"]["sha256"])
        selected = new["selected"]
        if (
            selected["output"]["prompt"] != new["positive"]
            or selected["output"]["seed"] != shard["seed"]
            or file_hash(selected["output"]["path"]) != selected["output"]["sha256"]
            or selected["output"]["sha256"] in recipe["rows"]
        ):
            raise ValueError(f"Replacement teacher image differs for {shard['row']}")
        recipe["rows"][selected["output"]["sha256"]] = dict(entry, explicit=new["explicit"])
        data["row"] = dict(
            row,
            positive=new["positive"],
            selection=dict(row["selection"], positive=selected, replaced=previous),
        )
        changed[shard["row"]] = dict(
            previous=previous["output"]["sha256"], positive=selected["output"]["sha256"]
        )
    new_identity = dict(
        identity,
        field_recipe=recipe,
        teacher_replacement=dict(
            schema="final-boss-teacher-replacement-v1",
            parent_cache=parent.index["fingerprint"],
            rows=changed,
        ),
    )
    fingerprint = digest(new_identity)
    if destination.exists():
        cache = TargetCache(destination, verify=True)
        if cache.index["identity"] != new_identity:
            raise ValueError("Existing replacement targets differ from this selection")
        return cache
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp, runtime.mixer.scales({}):
        staged = Path(tmp) / "targets"
        staged.mkdir()
        shards = []
        for shard in parent.index["shards"]:
            data = loaded[shard["row"]]
            row = data["row"]
            entry = recipe["rows"][row["selection"]["positive"]["output"]["sha256"]]
            (staged / entry["matte"]).write_bytes(
                (parent.directory / entry["matte"]).read_bytes()
            )
            positive = runtime.encode(row["positive"])
            records = teacher_records(
                runtime, data["embedding"].to(runtime.device), positive, shard["seed"]
            )
            context = field_context(
                runtime, recipe, staged, row, records[0]["latent"].shape[-2:]
            )
            for record in records:
                record["positive"] = target_field(
                    runtime,
                    record,
                    record["neutral"].to(runtime.device),
                    record["positive"].to(runtime.device),
                    context,
                ).cpu()
            if shard["row"] in changed:
                # The neutral trajectory and its base velocity belong to the scene.
                for new, old in zip(records[:sampling(runtime).steps], data["records"][:sampling(runtime).steps], strict=True):
                    if not all(torch.equal(new[k], old[k]) for k in ("latent", "neutral")):
                        raise ValueError("Neutral trajectory was not reproduced")
                data["records"] = records
                data["positive_embedding"] = positive.cpu()
            else:
                for new, old in zip(records, data["records"], strict=True):
                    if new.keys() != old.keys() or not all(
                        torch.equal(new[k], old[k]) if torch.is_tensor(old[k]) else new[k] == old[k]
                        for k in old
                    ):
                        raise ValueError(
                            f"Unchanged scene {shard['row']} was not reproduced exactly"
                        )
            data["fingerprint"] = fingerprint
            output = staged / shard["path"]
            save_tensor_file(output, data)
            shards.append(dict(shard, sha256=file_hash(output)))
        atomic_json(
            staged / "index.json",
            dict(
                identity=new_identity,
                input_fingerprint=fingerprint,
                shards=shards,
                fingerprint=digest(dict(input=fingerprint, shards=shards)),
            ),
        )
        staged.rename(destination)
    return TargetCache(destination, verify=True)


@torch.no_grad()
def quiet_boss_background(runtime, parent, destination, floor, dose=1.0):
    """Derive a late-cues cache that teaches less of the Boss teacher's change to the surroundings.

    The parent cache weights the teacher's edit by 0.45 outside the character, so a
    teacher that repaints its scene teaches the slider to repaint scenes. Here the
    weight outside the character falls to ``floor`` while the character keeps the
    scale it has in the parent, times ``dose``. Each scene is regenerated from its prompts and must
    reproduce the parent's fields under the parent's recipe before the new fields
    are written.
    """
    identity = parent.index["identity"]
    earlier = identity["field_recipe"]
    if (
        identity["layout"] != "final-boss/late-cues-v1"
        or identity["model"] != runtime.identity
        or "background" in earlier
    ):
        raise ValueError("Start from a late-cues cache at the 0.45 floor for this runtime")
    if not 0 < dose <= 2 or (floor == 0.45 and dose == 1):
        raise ValueError("A target dose lies in (0, 2], and the parent's own floor needs another dose")
    stronger = {} if dose == 1 else dict(dose=dose)
    recipe = dict(earlier, background=floor, **stronger)
    new_identity = dict(
        identity,
        field_recipe=recipe,
        background=dict(
            schema="final-boss-quiet-background-v1",
            parent_cache=parent.index["fingerprint"],
            floor=floor,
            **stronger,
        ),
    )
    fingerprint = digest(new_identity)
    if destination.exists():
        cache = TargetCache(destination, verify=True)
        if cache.index["identity"] != new_identity:
            raise ValueError("Existing targets differ from this background floor")
        return cache
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp, runtime.mixer.scales({}):
        staged = Path(tmp) / "targets"
        staged.mkdir()
        shards = []
        for shard in parent.index["shards"]:
            data = torch.load(
                parent.directory / shard["path"], map_location="cpu", weights_only=True
            )
            row = data["row"]
            entry = recipe["rows"][row["selection"]["positive"]["output"]["sha256"]]
            (staged / entry["matte"]).write_bytes(
                (parent.directory / entry["matte"]).read_bytes()
            )
            records = teacher_records(
                runtime,
                data["embedding"].to(runtime.device),
                data["positive_embedding"].to(runtime.device),
                shard["seed"],
            )
            shape = records[0]["latent"].shape[-2:]
            before = field_context(runtime, earlier, staged, row, shape)
            after = field_context(runtime, recipe, staged, row, shape)
            for record, old in zip(records, data["records"], strict=True):
                fields = [
                    target_field(
                        runtime,
                        record,
                        record["neutral"].to(runtime.device),
                        record["positive"].to(runtime.device),
                        context,
                    ).cpu()
                    for context in (before, after)
                ]
                record["positive"] = fields[0]
                if record.keys() != old.keys() or not all(
                    torch.equal(record[k], old[k]) if torch.is_tensor(old[k]) else record[k] == old[k]
                    for k in old
                ):
                    raise ValueError(f"Scene {shard['row']} was not reproduced exactly")
                record["positive"] = fields[1]
            data["records"] = records
            data["fingerprint"] = fingerprint
            output = staged / shard["path"]
            save_tensor_file(output, data)
            shards.append(dict(shard, sha256=file_hash(output)))
        atomic_json(
            staged / "index.json",
            dict(
                identity=new_identity,
                input_fingerprint=fingerprint,
                shards=shards,
                fingerprint=digest(dict(input=fingerprint, shards=shards)),
            ),
        )
        staged.rename(destination)
    return TargetCache(destination, verify=True)


@torch.no_grad()
def add_boss_scenes(runtime, parent, destination, scenes, *, variation=None, whole_scene=False,
                    edit_scale=None, scene_method=SCENE_METHOD):
    """Build a cache from selected image pairs or extend the parent's frozen recipe.

    With no parent, ``scenes`` are the whole teaching set of a new ``variation``.

    ``edit_scale`` multiplies the taught edit of a new whole-scene set. A guided sampler uses its CFG.

    ``scenes`` maps a new scene id to its ``neutral`` and ``positive`` prompts, its
    ``seed``, and the rendered ``neutral_image`` and ``positive_image`` records.
    Blended recipes also require the archived ``explicit`` prompt, and masked
    recipes require the neutral character's ``matte``. When extending a parent,
    its field recipe is inherited. Every parent scene is regenerated through the
    same code and must equal the parent tensors before anything is written.
    """
    if whole_scene and parent is not None:
        scene_method = parent.index["identity"]["field_recipe"]["method"]
    if whole_scene and scene_method not in (SCENE_METHOD, BLENDED_SCENE_METHOD):
        raise ValueError(f"Unknown whole-scene teacher target: {scene_method}")
    layout = "vibe/" + scene_method if whole_scene else "final-boss/late-cues-v1"
    if parent is None:
        if not variation:
            raise ValueError("A new teaching set names its variation")
        identity = dict(
            model=runtime.identity,
            manifest_sha256=digest({k: {f: v for f, v in s.items() if f != "matte"} for k, s in scenes.items()}),
            split="train",
            variation=variation,
            resolution=512,
            steps=sampling(runtime).steps,
            cfg=sampling(runtime).cfg,
            layout=layout,
            field_recipe=dict(method=scene_method if whole_scene else "late-cues-v1", rows={}),
        )
        if edit_scale is not None:
            if not whole_scene or not math.isfinite(edit_scale) or edit_scale <= 0:
                raise ValueError("An edit scale is a positive factor for a whole-scene set")
            identity["field_recipe"]["edit_scale"] = float(edit_scale)
        earlier = []
    else:
        identity = parent.index["identity"]
        earlier = parent.index["shards"]
    recipe = json.loads(json.dumps(identity["field_recipe"]))
    known = {shard["row"] for shard in earlier}
    if (
        identity["layout"] != layout
        or identity["model"] != runtime.identity
        or not scenes
        or known & set(scenes)
    ):
        raise ValueError("Add new scenes to a late-cues cache for this runtime")
    mattes = {}
    for name, scene in scenes.items():
        for side in ("neutral", "positive"):
            image = scene[f"{side}_image"]
            if file_hash(image["path"]) != image["sha256"]:
                raise ValueError(f"The {side} image of {name} differs from its record")
        if scene["positive_image"]["sha256"] in recipe["rows"] or Path(name).name != name:
            raise ValueError(f"Scene {name} repeats a teacher image or is not a plain name")
        entry = dict(neutral_sha256=scene["neutral_image"]["sha256"])
        if recipe["method"] != SCENE_METHOD:
            entry["explicit"] = scene["explicit"]
        recipe["rows"][scene["positive_image"]["sha256"]] = entry
        if not whole_scene:
            matte = Path(scene["matte"])
            mattes[name] = matte.read_bytes()
            recipe["rows"][scene["positive_image"]["sha256"]].update(matte=f"{name}.png", matte_sha256=file_hash(matte))
    new_identity = dict(
        identity,
        field_recipe=recipe,
        added_scenes=dict(
            schema=scene_method if whole_scene else "final-boss-added-scenes-v1",
            parent_cache=parent and parent.index["fingerprint"],
            rows=sorted(scenes),
        ),
    )
    fingerprint = digest(new_identity)
    if destination.exists():
        cache = TargetCache(destination, verify=True)
        if cache.index["identity"] != new_identity:
            raise ValueError("Existing targets differ from these added scenes")
        return cache
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp, runtime.mixer.scales({}):
        staged = Path(tmp) / "targets"
        staged.mkdir()
        shards = []

        def write(shard, data, records):
            row = data["row"]
            context = field_context(runtime, recipe, staged, row, records[0]["latent"].shape[-2:])
            for record in records:
                record["positive"] = target_field(
                    runtime,
                    record,
                    record["neutral"].to(runtime.device),
                    record["positive"].to(runtime.device),
                    context,
                ).cpu()
            earlier = data.get("records")
            if earlier is not None:
                for new, old in zip(records, earlier, strict=True):
                    if new.keys() != old.keys() or not all(
                        torch.equal(new[k], old[k]) if torch.is_tensor(old[k]) else new[k] == old[k]
                        for k in old
                    ):
                        raise ValueError(f"Parent scene {shard['row']} was not reproduced exactly")
            data = dict(data, records=records, fingerprint=fingerprint)
            output = staged / shard["path"]
            save_tensor_file(output, data)
            shards.append(dict(shard, sha256=file_hash(output)))

        for shard in earlier:
            data = torch.load(
                parent.directory / shard["path"], map_location="cpu", weights_only=True
            )
            entry = recipe["rows"][data["row"]["selection"]["positive"]["output"]["sha256"]]
            if not whole_scene:
                (staged / entry["matte"]).write_bytes((parent.directory / entry["matte"]).read_bytes())
            records = teacher_records(
                runtime,
                data["embedding"].to(runtime.device),
                data["positive_embedding"].to(runtime.device),
                shard["seed"],
            )
            write(shard, data, records)
        for name, scene in scenes.items():
            if not whole_scene:
                (staged / f"{name}.png").write_bytes(mattes[name])
            neutral, positive = runtime.encode(scene["neutral"]), runtime.encode(scene["positive"])
            sides = {
                side: dict(
                    output=dict(
                        scene[f"{side}_image"], prompt=scene[side], seed=scene["seed"]
                    )
                )
                for side in ("neutral", "positive")
            }
            row = dict(
                id=name,
                neutral=scene["neutral"],
                positive=scene["positive"],
                seeds=[scene["seed"]],
                selection=sides,
                split=identity["split"],
                variation=identity["variation"],
            )
            data = dict(
                row=row,
                seed=scene["seed"],
                embedding=neutral.cpu(),
                positive_embedding=positive.cpu(),
            )
            shard = dict(path=f"{name}-{scene['seed']}.pt", count=2 * sampling(runtime).steps, row=name, seed=scene["seed"])
            write(shard, data, teacher_records(runtime, neutral, positive, scene["seed"]))
        atomic_json(
            staged / "index.json",
            dict(
                identity=new_identity,
                input_fingerprint=fingerprint,
                shards=shards,
                fingerprint=digest(dict(input=fingerprint, shards=shards)),
            ),
        )
        staged.rename(destination)
    return TargetCache(destination, verify=True)

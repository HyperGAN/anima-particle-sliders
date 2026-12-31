"""Train a visual phrase from matched scenes, then calibrate and verify its final RAW."""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
import fcntl
import math
import os
import sys

CODE = Path(__file__).resolve().parent
sys.path[:0] = [str(CODE), str(CODE.parent / "post-training")]

from lumen_studio.contracts import atomic_json, digest, file_hash
from lumen_studio.export_v2 import (EXPORT_V2, calibrated_raw, export_fields, export_policy,
                                     retained_delivery_path, verify_retained_delivery)
from lumen_studio.model_profiles import sampling
from lumen_studio.particles import ParticleAdapter
from lumen_studio.paired_profile import study_formulation
from lumen_studio.study.boss_targets import (
    BLENDED_SCENE_LAYOUT, BLENDED_SCENE_METHOD, SCENE_LAYOUT, SCENE_METHOD, add_boss_scenes,
)
from lumen_studio.study.judge import StudyJudge, provider_identity
from lumen_studio.study.teaching_profiles import profile_of, treatments
from lumen_studio.study.objectives import MATCHED_GAIN
from lumen_studio.study.outputs import Outputs, Unmeasured, read
from lumen_studio.study.scalar_search import search_constant
from lumen_studio.study.training import arm_path, train
from lumen_studio.study.working_score import DrawingReader, effect
from lumen_studio.vibe_integrity import FrameIntegrity

import comparison_inputs
from campaign import MODEL, ROOT, open_runtime
from paired_review import review, review_policy
from prompt_writer import current_spec, rewrite_baseline
import questions
from lumen_studio.study import directional_edits as edits
import teacher_checks
from scene_score import SceneReader
from retained import checkpoint
from slider_export import export_slider, expose_targets, recover_publication
from teacher_budget import teaching_budget
from teacher_extension import load_extension, next_scenes
from teacher_selection import (
    LIMIT, MAX_NEUTRAL_SCORE, MIN_QUALITY, MIN_VIBE_SCORE, adaptive_selection, admit_reading, select_teachers,
    eligible_for_checks, unit as unit_score, unmeasured_attempt,
)

VERSION = "matched-scene-v2"


def collect(out, spec, pool, reader, attempts=None, *, provider=None, batch_size=8, limit=None):
    limit = LIMIT if limit is None else limit
    scenes = {s["id"]: s for s in spec["teaching"]}
    selection = dict(protocol=VERSION, metric="boss", minimum_score=MIN_VIBE_SCORE,
                     max_neutral_score=MAX_NEUTRAL_SCORE, limit=limit, teaching=digest(spec["teaching"]))
    root = out.root
    profile = profile_of(spec.get("prompt_writer", {}), spec["vibe"])
    directional = edits.enabled(spec)
    fixed = bool(profile or directional)
    if directional:
        selection.update(edit_policy=edits.POLICY, metric="matched_directional_gain", batch_size=batch_size,
                         max_graded_start=edits.MIDPOINT, min_gain=float(edits.MIN_GAIN),
                         min_direction=edits.MIN_DIRECTION)
    if profile:
        selection.update(teaching_profile=profile, batch_size=batch_size, min_check=teacher_checks.MIN_CHECK)
        reader = reader.for_teaching(profile)
    policy = review_policy(root, frozen=bool(spec.get("catalog")))
    if policy:
        selection["review"] = policy
    extension = load_extension(root, selection["teaching"])
    for batch in extension["batches"]:
        if fixed and any(scene["id"] in scenes or not scene["id"].startswith("teaching-extra-")
                           for scene in batch["scenes"]):
            raise ValueError("Additional teacher prompts overlap the original collection")
        scenes.update((scene["id"], scene) for scene in batch["scenes"])
    if fixed:
        if len({s["seed"] for s in scenes.values()}) != len(scenes):
            raise ValueError("Teaching scenes require distinct seeds")
    if profile:
        for name, scene in scenes.items():
            if scene["treatments"] != treatments(profile, scene["neutral"], revised=name.startswith("teaching-extra-")):
                raise ValueError("Teaching treatments changed under this run")
    path, progress = root / "teachers.json", root / "teacher-rounds.json"
    saved = {p: read(p) for p in (path, progress, root / "teachers-incomplete.json") if p.exists()}
    receipts = list(saved.values())
    if any(doc.get("selection", {}).get("teaching_profile") != profile or (
            fixed and (doc.get("selection") != selection or doc.get("admission") is not None)) for doc in receipts):
        raise ValueError("Teaching profile changed under this run")
    prior = next((doc for doc in receipts if doc.get("selection") == selection), receipts[0] if receipts else {})
    if policy:
        # The journal is bound to the original admissions, never to the revised gallery.
        prior = saved.get(progress, {})
        if any(doc.get("selection") != selection for doc in receipts):
            raise ValueError("The teaching specification changed under this run")
        if (path.is_file() or (root / "teacher-review.json").is_file()) and len(prior.get("kept", {})) != limit:
            raise ValueError("Missing original admissions for teacher review")
    if prior and prior["vibe"] != spec["vibe"]:
        raise ValueError("Teacher rounds belong to a different phrase")
    rounds = prior.get("record", [])
    starts = prior.get("starting_images", [])
    awaiting = prior.get("unmeasured_starts", [])
    if fixed and prior:
        teacher_checks.verify_rounds(out.runtime, scenes, [*rounds, *starts, *awaiting])
    admission = prior.get("admission")
    if admission is not None and admission["batch_size"] != batch_size:
        raise ValueError("Teacher admission batch size changed across continuation")
    retained = prior.get("kept") if admission is not None else None

    def starting_status(baseline):
        if (baseline["structure"] == "unmeasured" or baseline["effect"] is None or baseline["broken"] is None
                or directional and not edits.valid(baseline.get("headroom"))):
            return "unmeasured"
        min_quality = teacher_checks.MIN_CHECK if profile else MIN_QUALITY
        suitable = (edits.control(baseline["effect"], baseline["headroom"], MAX_NEUTRAL_SCORE)
                    if directional else baseline["effect"] <= MAX_NEUTRAL_SCORE)
        if (baseline["structure"] != "pass" or not suitable
                or baseline["broken"] > 1 - min_quality):
            return "rejected"
        return "accepted"

    def measure_rows(rows, *, retry=False):
        # Each neutral is read once, regardless of how many treatments share it.
        baselines = {id(row): pool.submit(reader.single, row["neutral"]) for row in rows if "baseline" not in row}
        jobs = []
        for row in rows:
            baseline = row["baseline"] if "baseline" in row else baselines[id(row)].result()
            for option in row["options"]:
                if retry and option.get("reading_status") != "unmeasured":
                    continue
                status = starting_status(baseline)
                if status != "accepted":
                    option.update(reading_status=status,
                                  original=baseline["effect"], baseline_structure=baseline["structure"],
                                  off_broken=baseline["broken"], candidate_structure=None, quality=None,
                                  boss=None, matched=None, case=None)
                    continue
                jobs.append((option, pool.submit(reader.measure, row["neutral"], option["image"], baseline)))
        for option, job in jobs:
            row = job.result()
            option.update({k: v for k, v in row.items() if k != "on"})
            option["reading_status"] = "unmeasured" if row["case"] is None else "measured"
            if profile and eligible_for_checks(option, profile=profile):
                option["check_reason"] = teacher_checks.verdict(profile, option.get("checks"))
                if option["check_reason"] == "unmeasured":
                    option["reading_status"] = "unmeasured"

    def selected():
        minimum_score = admission["minimum_score"] / 100 if admission is not None else MIN_VIBE_SCORE
        return select_teachers(rounds, scenes, limit=limit, minimum_score=minimum_score, retained=retained,
                               profile=profile, directional=directional)

    def unanswered(rows):
        # A measured failure alongside a missing reading is not an empty batch.
        # A proven winner needs no further reads to fill its own scene.
        return fixed and any(row["scene"] not in kept and any(
            option["reading_status"] == "unmeasured" for option in row["options"]) for row in rows)

    def receipt(kept):
        result = dict(vibe=spec["vibe"], selection=selection, record=rounds, kept=kept,
                      starting_images=starts, unmeasured_starts=awaiting)
        if admission is not None:
            result["admission"] = admission
        return result

    def finish(result):
        if policy:
            result = review(out, result, scenes, replay=path in saved)
            if path in saved:
                final = saved[path]
                if final != result or any(list(final[key]) != list(result[key]) for key in ("admitted", "kept")):
                    raise ValueError("Final teachers differ from the paired review")
                return final
        atomic_json(path, result)
        return result

    if policy and len(prior.get("kept", {})) == limit:
        # A paused review must not remeasure other unanswered options or buy new starts.
        if prior["kept"] != selected():
            raise ValueError("Original teachers differ from their recorded admission decisions")
        return finish(receipt(prior["kept"]))
    if path.exists() and prior is receipts[0] and prior.get("selection") == selection:
        if len(prior["kept"]) != limit or prior["kept"] != selected():
            raise ValueError("Final teachers differ from their recorded admission decisions")
        return prior
    legacy = bool(prior) and prior.get("selection") != selection
    if legacy and prior.get("selection", {}).get("protocol") == VERSION:
        raise ValueError("The teaching specification changed under this run")
    # Earlier mixed batches stored unanswered OFF images among rejected starts.
    # Recover those images before asking for replacement prompts or seeds.
    awaiting += [row for row in rounds if not row["options"] and row.get("starting_status") == "unmeasured"]
    rounds = [row for row in rounds if row["options"] or row.get("starting_status") != "unmeasured"]
    pending = [row for row in rounds if row["options"] and (legacy or any(
        o.get("reading_status") == "unmeasured" for o in row["options"]))]
    if pending and admission is not None and not legacy:
        kept = selected()
        for row in pending:
            first_measurement = unmeasured_attempt(row)
            measure_rows([row], retry=True)
            kept = admit_reading(admission, rounds, row, scenes, kept, limit, first_measurement=first_measurement)
    else:
        if pending:
            measure_rows(pending, retry=not legacy)
        kept = selected()
    if not fixed and attempts is None and admission is None:
        admission = dict(batch_size=batch_size, attempts=0, admitted=0, minimum_score=round(MIN_VIBE_SCORE * 100),
                         changes=[])
    attempt = max((row.get("attempt", 0) for row in (*rounds, *starts, *awaiting)), default=-1) + 1
    if pending:
        atomic_json(progress, receipt(kept))
        # An unresolved image in an otherwise measured round can be a persistent ambiguity.
        # A completely unanswered last round is the outage that originally paused collection.
        latest = [row for row in rounds if row.get("attempt", 0) == attempt - 1]
        if len(kept) < limit and (unanswered(pending) or (latest and all(unmeasured_attempt(row) for row in latest))):
            raise Unmeasured("Saved teacher images are still unmeasured; resume to retry the same round")

    def admit(rows):
        nonlocal kept
        if admission is None:
            rounds.extend(rows)
            kept = selected()
        else:
            kept = adaptive_selection(admission, rounds, rows, scenes, kept, limit)

    def admit_starts(rows, readings, *, pause_on_outage=True):
        for row, reading in zip(rows, readings, strict=True):
            row["baseline"] = reading.result()
            row["starting_status"] = starting_status(row["baseline"])
        # Accepted, rejected and unanswered starts can occur in the same batch.
        awaiting.extend(row for row in rows if row["starting_status"] == "unmeasured")
        staged = set(kept) | {row["scene"] for row in starts}
        for row in rows:
            if row["starting_status"] == "accepted":
                if row["scene"] in staged:
                    rounds.append(row)  # Another seed already filled this slot. Keep the OFF reading.
                else:
                    starts.append(row)
                    staged.add(row["scene"])
        admit([row for row in rows if row["starting_status"] == "rejected"])
        atomic_json(progress, receipt(kept))
        if (fixed and awaiting) or (pause_on_outage and len(starts) < limit - len(kept)
                                     and all(unmeasured_attempt(row) for row in rows)):
            raise Unmeasured("Starting images were unmeasured; resume to retry the saved images")

    if awaiting and len(kept) < limit:
        staged = set(kept) | {row["scene"] for row in starts}
        retry_starts = [row for row in awaiting if row["scene"] not in staged]
        awaiting = [row for row in awaiting if row["scene"] in staged]
        if retry_starts:
            # One persistently unanswered image in an otherwise measured batch
            # can still be replaced. A whole unanswered batch pauses on its saved images.
            last_attempt = max(row.get("attempt", 0) for row in retry_starts)
            whole_batch = all(row.get("attempt", 0) != last_attempt for row in (*rounds, *starts))
            readings = [pool.submit(reader.single, row["neutral"]) for row in retry_starts]
            admit_starts(retry_starts, readings, pause_on_outage=whole_batch)
    while len(kept) < limit:
        needed = limit - len(kept)
        if fixed:
            needed = min(needed, batch_size)
            if starts and len(rounds) + len(starts) >= 2 * len(spec["teaching"]):
                needed = min(needed, len(starts))
        if len(starts) >= needed:
            rows = starts[:needed]
            for row in rows:
                scene = scenes[row["scene"]]
                row["options"] = [dict(t, image=asdict(out.image(t["positive"], row["seed"])))
                                  for t in scene["treatments"]]
            measure_rows(rows)
            del starts[:needed]
            admit(rows)
            atomic_json(progress, receipt(kept))
            if unanswered(rows) or all(unmeasured_attempt(row) for row in rows):
                raise Unmeasured("Teacher treatments were unmeasured; resume to retry the saved images")
            print(f"Teacher round {attempt}: {len(kept)}/{limit} scenes qualified", flush=True)
            continue
        if attempts is not None and attempt >= attempts:
            break

        staged = {row["scene"] for row in starts}
        unavailable = set(kept) | staged
        if attempts is None or fixed:
            unavailable.update(row["scene"] for row in (*rounds, *awaiting))
        gap = needed - len(starts)
        candidates = [scene for scene in spec["teaching"] if scene["id"] not in unavailable][:gap]
        if fixed:
            # An empty measured batch calls for new captions, never a weaker
            # cutoff. Bound both the rewrite and the overall render budget.
            # Count consecutive measured misses, even after a partial success.
            first_empty, second_empty = teacher_checks.empty_batches(rounds, kept, batch_size)
            if first_empty or extension["batches"]:
                candidates = []
            remaining = 2 * len(spec["teaching"]) - len(unavailable)
            if remaining <= 0 or second_empty:
                atomic_json(progress, receipt(kept))
                raise RuntimeError(
                    f"Only {len(kept)}/{limit} teaching pairs qualified at the fixed {MIN_VIBE_SCORE:.0%} minimum "
                    f"after {len(rounds)} measured scenes. Revise the scenes before training."
                )
            gap = min(gap, remaining)
            candidates = candidates[:gap]
        if not candidates and spec.get("catalog"):
            raise Unmeasured("Catalog exhausted before enough teachers passed the app's admission checks")
        if not candidates:
            candidates = next_scenes(root, spec, scenes, kept, attempt, len(kept) + gap, extension,
                                     provider, sampling(getattr(out, "runtime", None)))
            scenes.update((scene["id"], scene) for scene in candidates)
        rows, readings = [], []
        for scene in candidates:
            seed = scene["seed"] if fixed or spec.get("catalog") else scene["seed"] + 104729 * attempt
            neutral = asdict(out.image(scene["neutral"], seed))
            rows.append(dict(scene=scene["id"], seed=seed, framing=scene["framing"], attempt=attempt,
                             neutral=neutral, options=[]))
            readings.append(pool.submit(reader.single, neutral))
        admit_starts(rows, readings)
        attempt += 1
    result = receipt(kept)
    if len(kept) < limit:
        atomic_json(progress, result)
        raise RuntimeError(f"Only {len(kept)}/{limit} scenes qualified after {attempt} teacher rounds")
    return finish(result)


@contextmanager
def loaded(rt, out, step, raw):
    """Install one saved RAW and hand back a function that renders a panel at a constant alpha."""
    if file_hash(raw["path"]) != raw["sha256"]:
        raise ValueError("Retained RAW differs from the selected checkpoint")
    adapter = ParticleAdapter.for_export(rt.transformer, raw["path"]).to(rt.device)
    meta = adapter.load_export(raw["path"], model_identity=rt.identity)
    if meta["step"] != step or meta["weights"] != "live":
        raise ValueError("Expected live RAW weights at the selected step")
    adapter.requires_grad_(False).eval()
    key = f"regime-{step}"
    rt.mixer.add(key, adapter)

    def render(cases, alpha):
        return {c: asdict(out.image(case["prompt"], case["seed"], raw=raw["sha256"], variation=key,
                                    gains=[alpha] * sampling(rt).steps)) for c, case in cases.items()}

    try:
        yield render
    finally:
        rt.mixer.close()


def save_measurement(path, document):
    if path.is_file():
        previous = read(path)
        if digest(document) == digest(previous):
            return
        atomic_json(path.parent / "history" / f"{path.stem}-{digest(previous)}.json", previous)
    atomic_json(path, document)


def strength_policy(*, grid=None, maximum=None, minimum_working=None, hillclimb=False,
                    minimum_effect=None, minimum_clear=None, tolerance=None):
    """Canonicalize only the opt-in policies. Keep old searches and receipts unchanged."""
    if type(hillclimb) is not bool:
        raise ValueError("Hillclimb must be a boolean")
    clarity = hillclimb or minimum_effect is not None or minimum_clear is not None
    if maximum is None:
        maximum = 3. if hillclimb else 5.
    if not clarity and grid is None and maximum == 5.0 and minimum_working is None and tolerance is None:
        return None
    if clarity:
        minimum_effect = MIN_VIBE_SCORE if minimum_effect is None else minimum_effect
        minimum_clear = 3 if minimum_clear is None else minimum_clear
        minimum_working = 2 if minimum_working is None else minimum_working
        if not unit_score(minimum_effect) or minimum_effect <= MAX_NEUTRAL_SCORE:
            raise ValueError("Minimum effect must exceed the neutral ceiling and be at most one")
        if type(minimum_clear) is not int or minimum_clear < 1:
            raise ValueError("Minimum clear scene count must be a positive integer")
        if tolerance is None:
            tolerance = 1 / 128 if hillclimb else 1 / 32
    if minimum_working is not None and (type(minimum_working) is not int or minimum_working < 1):
        raise ValueError("Minimum working scene count must be a positive integer")
    # The shared search validates caps and the entire grid before any real render.
    options = {} if tolerance is None else dict(tolerance=tolerance)
    if hillclimb:
        options["hillclimb"] = True
    probes = search_constant(lambda _: None, maximum=maximum, grid=grid, **options)
    policy = dict(version="matched-scene-strength-v1", maximum=float(maximum),
                  grid=None if grid is None else [float(a) for a in probes],
                  objective="effect-max" if minimum_working is None else "lowest-working",
                  minimum_working=minimum_working, target=None if minimum_working is None else 0.0, **options)
    if clarity:
        policy.update(version="matched-scene-clarity-v1", objective="clear-preservation",
                      minimum_effect=float(minimum_effect), minimum_clear=minimum_clear,
                      hillclimb=hillclimb, minimum_score=0., target=None, dose_penalty=.08)
    return policy


def clarity_panel(rows, policy, *, panel_size=None):
    """Apply the search fractions to a measured panel. panel_size is the original search size."""
    n = len(rows)
    panel_size = n if panel_size is None else panel_size
    if not n or panel_size < 1:
        return dict(status="unmeasured", reason="unmeasured", clear=None, working=None, raw_gain=None, useful=None)
    counts = dict(required_clear=math.ceil(n * policy["minimum_clear"] / panel_size),
                  required_working=math.ceil(n * policy["minimum_working"] / panel_size))
    def missing(reason, failed=False):
        return dict(status="fail" if failed else "unmeasured", reason=reason,
                    clear=None, working=None, raw_gain=None, useful=None, **counts)
    values = list(rows.values())
    if any(row.get("candidate_structure") == "fail" for row in values):
        return missing("damaged", failed=True)
    if any(row.get("baseline_structure") != "pass" for row in values):
        return missing("baseline_structure", any(row.get("baseline_structure") == "fail" for row in values))
    if any(row.get("candidate_structure") != "pass" for row in values):
        return missing("ambiguous_structure")
    if any(not unit_score(row.get(key)) for row in values for key in ("boss", "original", "quality", "matched")):
        return missing("unmeasured")
    threshold = policy["minimum_effect"]
    if any(row["original"] >= threshold for row in values):
        return missing("baseline_effect", failed=True)
    directional = any("direction" in row or "headroom" in row for row in values)
    if directional:
        if any(not edits.valid(row.get(k)) for row in values for k in ("direction", "headroom")):
            return missing("unmeasured")
        if any(not edits.control(row["original"], row["headroom"], MAX_NEUTRAL_SCORE) for row in values):
            return missing("baseline_effect", failed=True)
    usable = [row for row in values if not directional
              or edits.improves(row["original"], row["boss"], row["direction"])]
    clear = [row for row in usable if row["boss"] >= threshold and row["matched"] >= .5
             and effect(row["boss"], row["original"]) >= .5]
    working = sum(row["quality"] >= MIN_QUALITY for row in clear)
    raw_gain = fmean((row["boss"] - row["original"]) * row["quality"] for row in values)
    useful = math.fsum(min(1., max(0., (row["boss"] - row["original"]) / (threshold - row["original"])))
                       * row["quality"] for row in usable) / n
    reason = ("nonpositive_gain" if raw_gain <= 0 else "below_minimum_clear" if len(clear) < counts["required_clear"]
              else "below_minimum_working" if working < counts["required_working"] else "pass")
    return dict(status="pass" if reason == "pass" else "fail", reason=reason, clear=len(clear), working=working,
                raw_gain=raw_gain, useful=useful, **counts)


def scalar_options(policy):
    search = {key: policy[key] for key in ("grid", "maximum", "tolerance", "hillclimb") if key in policy}
    choose = (dict(minimum_score=policy["minimum_score"]) if "minimum_score" in policy
              else dict(target=policy["target"]))
    return search, choose


def drawing_identity(reader):
    drawing = getattr(getattr(reader, "out", None), "drawing", None)
    identity = getattr(drawing, "measurement_identity", None)
    return {} if identity is None else {"drawing": identity}


def bind_drawing_reader(root, drawing):
    """Also guard cached teachers and OFF readings that predate per-probe bindings."""
    path = root / "drawing-reader-identity.json"
    identity = getattr(drawing, "measurement_identity", None)
    if path.is_file():
        if read(path) != identity:
            raise ValueError("The drawing rubric changed under this run")
    elif identity is not None:
        if any((root / name).exists() for name in ("teachers.json", "teachers-incomplete.json",
                                                   "teacher-rounds.json", "search-scenes.json")):
            raise ValueError("Existing teachers or OFF readings have no matching drawing rubric")
        atomic_json(path, identity)


def search(root, render, pool, reader, step, raw, cases, unit=1.0, *,
           grid=None, maximum=None, minimum_working=None, hillclimb=False,
           minimum_effect=None, minimum_clear=None, tolerance=None):
    """Probe multiples of unit. Optionally maximize preservation after requiring a clear effect."""
    policy = strength_policy(grid=grid, maximum=maximum, minimum_working=minimum_working, hillclimb=hillclimb,
                             minimum_effect=minimum_effect, minimum_clear=minimum_clear, tolerance=tolerance)
    clarity = policy is not None and "minimum_effect" in policy
    identity = dict(protocol=VERSION, raw=raw["sha256"], cases=cases, **({} if unit == 1 else {"unit": unit}))
    if policy is not None:
        from particle_sliders.scalar_search import select_constant, verify_search
        if type(unit) not in (int, float) or not math.isfinite(unit) or unit <= 0:
            raise ValueError("The strength unit must be finite and positive")
        if policy["minimum_working"] is not None and policy["minimum_working"] > len(cases):
            raise ValueError("Minimum working scene count exceeds the search panel")
        if clarity and policy["minimum_clear"] > len(cases):
            raise ValueError("Minimum clear scene count exceeds the search panel")
        # Light, Natural and bounded effect-max share readings, never decisions.
        provider = root / "decision-provider.json"
        runtime = getattr(getattr(reader, "out", None), "runtime", None)
        identity.update(measurement="scene-panel-quality-v1", questions=getattr(reader, "questions", None),
                        runtime=getattr(runtime, "identity", None),
                        provider=read(provider) if provider.is_file() else None,
                        reader=getattr(reader, "measurement_identity", None), **drawing_identity(reader))
    binding = digest(identity)
    folder = root / "search" / f"{step}-{binding[:20]}"

    def probe_path(alpha):
        return folder / (float(alpha).hex() + ".json")

    def score(doc):
        rows = doc.get("rows", {})
        if not rows or set(rows) != set(cases):
            return None
        # A broken drawing rejects the strength. An uncertain structure reading does not: the paired
        # reader also returns it on clean images, and the quality term already marks damage down.
        if any(row.get("candidate_structure") not in ("pass", "ambiguous") or row.get("baseline_structure") != "pass"
               or None in (row.get("original"), row.get("boss"), row.get("quality", 1)) for row in rows.values()):
            return None
        return fmean((row["boss"] - row["original"]) * row.get("quality", 1) for row in rows.values())

    trials, raw_trials, reasons, working_counts = {}, {}, {}, {}
    clear_counts = {}
    damaged = set()

    def broken(doc):
        return any(row.get("candidate_structure") == "fail" for row in doc.get("rows", {}).values())

    def reason(doc, value):
        rows = doc.get("rows", {})
        if broken(doc):
            return "damaged"
        if any(row.get("baseline_structure") != "pass" for row in rows.values()):
            return "baseline_structure"
        if value is None:
            return "unmeasured"
        if minimum_working is not None:
            if any(row.get("candidate_structure") != "pass" for row in rows.values()):
                return "ambiguous_structure"
            if value <= 0:
                return "nonpositive_gain"
            if type(doc.get("working")) is not int:
                return "unmeasured"
            if doc["working"] < minimum_working:
                return "below_minimum_working"
        return "pass"

    def trial(alpha):
        if alpha in trials:
            return trials[alpha]
        path = probe_path(alpha)
        doc = read(path) if path.is_file() else {}
        if doc and doc["alpha"] != alpha:
            raise ValueError(f"Strength differs from its saved probe at {path}")
        if policy is not None and doc and doc.get("binding") != binding:
            raise ValueError(f"Measurement differs from its saved probe at {path}")

        # A known bad OFF cannot be repaired by rendering the same ON again.
        bad_off = policy is not None and any(row.get("baseline_structure") in ("ambiguous", "fail")
                                             for row in doc.get("rows", {}).values())
        missing = clarity and any(row.get("matched") is None or row.get("quality") is None
                                  for row in doc.get("rows", {}).values())
        if (score(doc) is None or missing) and not broken(doc) and not bad_off:
            try:
                doc = reader.panel(pool, cases, render(cases, alpha * unit))
            except (OSError, RuntimeError) as error:
                doc = dict(status="unmeasured", error_type=type(error).__name__)
            save_measurement(path, dict(alpha=alpha, **doc, **({"binding": binding} if policy else {})))
        if broken(doc):
            damaged.add(alpha)
        trials[alpha] = score(doc)
        if clarity:
            rows = doc.get("rows", {})
            panel = clarity_panel(rows if set(rows) == set(cases) else {}, policy)
            raw_trials[alpha] = trials[alpha]
            clear_counts[alpha] = panel["clear"]
            working_counts[alpha] = panel["working"]
            reasons[alpha] = panel["reason"]
            trials[alpha] = None
            if panel["useful"] is not None:
                utility = panel["useful"] / (1 + policy["dose_penalty"] * alpha)
                trials[alpha] = utility if panel["status"] == "pass" else -3 + panel["clear"] / len(cases) + utility
        elif policy is not None:
            raw_trials[alpha] = trials[alpha]
            working_counts[alpha] = doc.get("working")
            reasons[alpha] = reason(doc, trials[alpha])
            if reasons[alpha] != "pass":
                trials[alpha] = None
        return trials[alpha]

    # Replay the same walk after an interruption. A durable score or structural failure
    # is a cache hit. A missing reading gets one new attempt per invocation.
    if policy is None:
        search_constant(trial)
        for path in sorted(folder.glob("0x*.json")):
            trial(float.fromhex(path.stem))  # Keep extra strengths measured by older searches.
        eligible = [a for a, value in trials.items() if value is not None]
        alpha = max(eligible, key=lambda a: (trials[a], -a), default=None)
        name = "selection-effect-max-v2.json"
        record = sorted(trials.items())
    else:
        # A cached probe can participate only if the current policy actually requests it.
        options, choose = scalar_options(policy)
        measured = search_constant(trial, **options)
        alpha = select_constant(measured, **choose)
        record = list(measured.items())
        verify_search(record, alpha, **options, **choose)
        name = f"selection-{digest(policy)[:20]}.json"
    best = read(probe_path(alpha)) if alpha is not None else {}
    selection = dict(alpha=alpha, search=trials.get(alpha), trials=record,
                     working=best.get("working"), search_status=best.get("status"),
                     rows=best.get("rows", {}), damaged_strengths=sorted(damaged))
    if policy is not None:
        selection.update(policy=policy, measurement_binding=binding, raw_trials=list(raw_trials.items()),
                         reasons=list(reasons.items()), working_counts=list(working_counts.items()))
        binding = digest(dict(measurement=binding, policy=policy))
    if clarity:
        selection.update(clear_counts=list(clear_counts.items()), clear=clear_counts.get(alpha),
                         working=working_counts.get(alpha), search_status="pass" if alpha is not None else None)
        if alpha is None:
            nearest = max((a for a in trials if trials[a] is not None),
                          key=lambda a: (clear_counts[a], working_counts[a], trials[a], -a), default=None)
            selection["best_clear_diagnostic"] = None if nearest is None else dict(
                alpha=nearest, eligible=False, reason=reasons[nearest], clear=clear_counts[nearest],
                working=working_counts[nearest], raw_gain=raw_trials[nearest], score=trials[nearest],
                rows=read(probe_path(nearest))["rows"])
    save_measurement(folder / name, dict(binding=binding, selection=selection))
    return selection


def contact_sheet(pairs, path, width=256, columns=4):
    """Original above slider ON, for a quick look."""
    from PIL import Image

    rows = (len(pairs) + columns - 1) // columns
    sheet = Image.new("RGB", (width * columns, 2 * width * rows), (24, 25, 28))
    for index, (off, on) in enumerate(pairs):
        x, y = (index % columns) * width, (index // columns) * 2 * width
        for image, dy in ((off, 0), (on, width)):
            if file_hash(image["path"]) != image["sha256"]:
                raise ValueError("Contact sheet image differs from its measured SHA256")
            with Image.open(image["path"]) as picture_:
                sheet.paste(picture_.convert("RGB").resize((width, width), Image.Resampling.LANCZOS), (x, y + dy))
    sheet.save(path, quality=88)


def retained_curve(fit_directory, requested):
    available = {int(p.stem): p for directory in (fit_directory, fit_directory.with_name("previews"))
                 for p in directory.glob("*.json") if p.stem.isdecimal()}
    steps = [int(value) for value in requested.split(",")]
    if not set(steps).issubset(available):
        raise ValueError(f"Requested curve steps {steps} must be retained fit checkpoints: {sorted(available)}")
    return [(step, read(available[step])["raw"]) for step in steps]


def checkpoint_preview(out, watched, raw, variation, owner, pool, reader, unit=1.0):
    """``unit`` is the gain that reproduces the taught edit. The quick search tries multiples of it."""
    if not watched:
        return []
    profile = sampling(out.runtime)
    strengths = [unit * multiple for multiple in (1.0, .75, 1.25)]
    fallback = unit
    if profile.cfg > 1 and unit == 1:
        # Older runs froze raw targets. The conditional branch alone receives the
        # slider, so CFG amplifies its prediction error too. Include a low probe.
        fallback = 1 / profile.cfg
        if fallback not in strengths:
            strengths.append(fallback)
    elif profile.cfg > 1 and unit < 1:
        # Test whether a stronger edit is still intact when the near-unit
        # probes change little on a guided checkpoint.
        strengths.append(2 * unit)
    watched_by_id = {scene["id"]: scene for scene in watched}
    probe_ids = list(watched_by_id)[:2]

    def render(alpha, ids):
        gains = [alpha] * sampling(out.runtime).steps
        with owner.scheduled(gains) if owner else nullcontext():
            images = {}
            for sid in ids:
                scene = watched_by_id[sid]
                images[sid] = asdict(out.image(scene["neutral"], scene["seed"], raw=raw.sha256,
                                              variation=variation, gains=gains))
            return images

    off = {scene["id"]: asdict(out.image(scene["neutral"], scene["seed"])) for scene in watched}
    readings = {0.0: {sid: pool.submit(reader.single, off[sid]) for sid in probe_ids}}
    images = {}
    for alpha in strengths:
        try:
            images[alpha] = render(alpha, probe_ids)
        except (OSError, RuntimeError):
            continue
        readings[alpha] = {sid: pool.submit(reader.single, image) for sid, image in images[alpha].items()}
    done, pending = wait([task for group in readings.values() for task in group.values()], timeout=20)
    for task in pending:
        task.cancel()

    def reading(task):
        if task in done:
            try:
                return task.result()
            except (OSError, RuntimeError):
                pass
        return {}

    before = {sid: reading(task) for sid, task in readings[0.0].items()}
    valid = {sid: row["effect"] for sid, row in before.items()
             if row.get("structure") == "pass" and row.get("effect") is not None
             and (edits.control(row["effect"], row["headroom"], MAX_NEUTRAL_SCORE)
                  if "headroom" in row else row["effect"] <= MAX_NEUTRAL_SCORE)}
    scores = {}
    damaged = set()
    for alpha in images:
        after = {sid: reading(task) for sid, task in readings[alpha].items()}
        if any(row.get("structure") == "fail" for row in after.values()):
            damaged.add(alpha)
        elif valid and all(after[sid].get("structure") == "pass" and after[sid].get("effect") is not None
                           for sid in valid):
            scores[alpha] = fmean(after[sid]["effect"] - effect for sid, effect in valid.items())
    if scores:
        status = "measured"
        strength = max(scores, key=lambda alpha: (scores[alpha], -alpha))
        reason = ("Highest measured vibe gain in the quick strength search." if scores[strength] > 0
                  else "The quick strength search found no positive vibe gain.")
    else:
        candidates = list(images)
        if profile.mode == "non-turbo":
            candidates = [alpha for alpha in candidates if alpha not in damaged]
        if candidates:
            strength = fallback if fallback in candidates else candidates[0]
        elif profile.mode == "non-turbo" and damaged != set(strengths):
            # No available ON image is usable, and missing renders can still recover.
            return [dict(case=sid, seed=scene["seed"], strength=0., off=off[sid], on=off[sid],
                         selection_status="unmeasured",
                         reason="Showing the original while the slider-on preview is unavailable.")
                    for sid, scene in watched_by_id.items()]
        else:
            strength = fallback if fallback in images else next(iter(images), fallback)
        status = "damaged" if damaged == set(strengths) else "unmeasured"
        reason = ("Every tested strength produced a broken preview."
                  if status == "damaged" else "Quick strength search could not be measured.")
    chosen = images.get(strength, {})
    chosen.update(render(strength, [sid for sid in watched_by_id if sid not in chosen]))
    return [dict(case=sid, seed=scene["seed"], strength=strength, off=off[sid], on=chosen[sid],
                 selection_status=status, reason=reason)
            for sid, scene in watched_by_id.items()]


def fit(out, cache, watched, rates, updates, horizon, pool, reader, unit=1.0, *,
        architecture=None, federation=None):
    from lumen_studio.federated import Federation

    # Standalone fits and supervisors entering through fit_context configure
    # their worker directory at this boundary.
    if federation is None:
        federation = Federation.from_environment()
    choice = out.root / f"regime-rates-{updates}.json"
    if architecture and (recipe := os.environ.get("ANIMA_PAIRED_RECIPE")):
        from lumen_studio.paired_profile import fit_rates
        rates = fit_rates(rates, read(Path(recipe)))
    if choice.exists():
        rates = read(choice)["rates"]
    else:
        cursors = list((out.root / "rates").glob("*/cursor.json"))
        if len(cursors) == 1:
            rates = read(cursors[0])["rates"]
        atomic_json(choice, dict(rates=rates, updates=updates, horizon=horizon))

    def preview(raw, variation, owner):
        return checkpoint_preview(out, watched, raw, variation, owner, pool, reader, unit)

    result = train(out, cache, {}, rates, updates, "fit", schedule_horizon=horizon,
                   observation_steps=[min(48, updates)], preview=preview,
                   **(dict(federation=federation) if federation is not None else {}),
                   **(dict(architecture=architecture) if architecture else {}))
    if federation is not None and federation.goal is not None:
        record_federated_selection(out.root, federation.goal, result, rates, updates, horizon)
    return rates, result


def record_federated_selection(training, goal, result, rates, budget, horizon):
    """Require the committed participation goal before calibration or publication."""
    from lumen_studio.federated import validate_goal

    step, record = result["step"], result["federated"]
    reason = validate_goal(goal, record, step=step, budget=budget)
    if reason != "target_met":
        accepted = record["status"]["accepted_syncs"]
        raise RuntimeError(
            f"Insufficient worker participation at master step {step}. "
            f"Accepted {accepted} of {goal.min_accepted_syncs} required worker updates."
        )
    # Retain the cap's rate choice for training retries. Retained-checkpoint
    # lookup, exports and later refits use the actual step of the selected RAW.
    choice = training / f"regime-rates-{step}.json"
    selected = dict(rates=rates, updates=step, horizon=horizon)
    if choice.is_file():
        if read(choice) != selected:
            raise ValueError("Saved training rates or schedule differ at the selected master step")
    else:
        atomic_json(choice, selected)


def export_fixed(root, out, spec, result, updates, rates, profile, teacher_count, diagnostics=None, unit=1.0):
    raw = result["raw"]
    pairs = result.get("pairs", [])
    if ("export_v2" in result and pairs) or any(pair["strength"] != unit for pair in pairs):
        # The checkpoint preview may show a different strength from the fixed export.
        scenes = {scene["id"]: scene for scene in spec["watched"]}
        cases = {pair["case"]: dict(prompt=scenes[pair["case"]]["neutral"], seed=pair["seed"])
                 for pair in pairs}
        try:
            with loaded(out.runtime, out, updates, raw) as render:
                images = render(cases, unit)
            pairs = [dict(pair, strength=unit, on=images[pair["case"]]) for pair in pairs]
        except (OSError, RuntimeError):
            pairs = []
    off = {pair["case"]: pair["off"] for pair in pairs}
    on = {pair["case"]: pair["on"] for pair in pairs}
    receipt = dict(vibe=spec["vibe"], version=VERSION, teachers=teacher_count, updates=updates,
                   step=updates, raw=raw, rates=rates, alpha=unit, strength_mode="fixed", **export_fields(result),
                   **({"strength_unit": unit} if unit != 1 else {}),
                   **(diagnostics or {}),
                   **({"sampling": asdict(profile)} if profile.mode == "non-turbo" else {}),
                   samples=dict(sheet=str(root / "slider" / "samples.jpg") if pairs else None, off=off, on=on))
    write_samples = None
    if pairs:
        def write_samples(path):
            contact_sheet([(off[case], on[case]) for case in off], path)
    return export_slider(root, spec["vibe"], raw, unit, updates, write_samples, receipt)


def search_cases_for_run(root, reader, spec):
    receipt = root / "search-scenes.json"
    if receipt.is_file():
        cases = read(receipt)
        if set(cases) != {scene["id"] for scene in spec["search"]} or any(
                file_hash(case["off"]["path"]) != case["off"]["sha256"] for case in cases.values()):
            raise ValueError("Saved OFF evaluation scenes differ from the search receipt")
        return cases
    try:
        cases = reader.baseline_cases(spec["search"])
    except (OSError, RuntimeError) as error:
        raise Unmeasured("The search baselines could not be measured") from error
    atomic_json(receipt, cases)
    return cases


def reserve_panel_cases(path, binding, scenes, runtime, reader, measured):
    if path.is_file():
        saved = read(path)
        cases = saved["cases"]
        if saved["binding"] != binding or saved["cases_sha256"] != digest(cases):
            raise ValueError("Held-out cases differ from their reservation")
    elif measured:
        # Recover the selected caption and retry seed from an older partial panel.
        cases = {}
        for scene in scenes:
            name = scene["id"]
            off, row = measured["off"][name], measured["rows"][name]
            receipt = read(Path(off["path"]).with_name("render.json"))
            request = receipt["identity"]
            if (receipt["image"] != off or request["runtime"] != runtime.identity
                    or request["sampler"] != sampling(runtime).label or request["raw"] is not None):
                raise ValueError("Held-out OFF render differs from the partial panel")
            cases[name] = dict(prompt=request["prompt"], seed=request["seed"], off=off,
                               baseline=dict(effect=row["original"], broken=row["off_broken"],
                                             structure=row["baseline_structure"]), framing=scene["framing"])
    else:
        cases = reader.baseline_cases(scenes)
    if list(cases) != [scene["id"] for scene in scenes]:
        raise ValueError("Held-out cases differ from the frozen panel")
    off = {name: case["off"] for name, case in cases.items()}
    if measured and off != measured["off"]:
        raise ValueError("Held-out OFF images differ from the reserved cases")
    if not measured and any(file_hash(image["path"]) != image["sha256"] for image in off.values()):
        raise ValueError("Held-out OFF image differs from its receipt")
    if not path.is_file():
        atomic_json(path, dict(binding=binding, cases=cases, cases_sha256=digest(cases)))
    return cases


def verify_panel(root, group, scenes, runtime, raw, step, alpha, reader, pool, render, *,
                 policy=None, panel_size=None):
    path = root / "verification" / str(step) / f"{group}.json"
    identity = dict(protocol="matched-panel-v1", group=group, scenes=scenes, raw=raw["sha256"],
                    runtime=runtime.identity, alpha=alpha, questions=reader.questions,
                    provider=read(root / "decision-provider.json"), **drawing_identity(reader))
    clarity = group == "confirmation" and policy is not None and "minimum_effect" in policy
    if clarity:
        if not panel_size:
            raise ValueError("Confirmation needs the original search panel size")
        identity.update(policy=policy, search_panel_size=panel_size)
    binding = digest(identity)
    bound = path.parent / "panels" / group / f"{binding}.json"
    reservation = path.parent / "cases" / group / f"{binding}.json"
    previous = read(bound) if bound.is_file() else read(path) if path.is_file() else {}
    measured = {}
    if previous.get("binding") == binding:
        measured = {k: v for k, v in previous.items() if k not in ("raw", "alpha", "binding", "measurement_sha256")}
        if (previous["alpha"] != alpha or previous["raw"]["sha256"] != raw["sha256"]
                or digest(measured) != previous["measurement_sha256"]):
            raise ValueError(f"Held-out measurement differs from its receipt at {path}")
        expected = [scene["id"] for scene in scenes]
        if list(measured["rows"]) != expected or list(measured["off"]) != expected:
            raise ValueError(f"Held-out measurement differs from the frozen cases at {path}")
        for name, row in measured["rows"].items():
            for ref in (measured["off"][name], row["on"]):
                if file_hash(ref["path"]) != ref["sha256"]:
                    raise ValueError(f"Held-out image differs from its receipt at {path}")
        if measured["status"] in ("pass", "fail"):
            if reservation.is_file():
                reserve_panel_cases(reservation, binding, scenes, runtime, reader, measured)
            if not bound.is_file():
                atomic_json(bound, previous)
            save_measurement(path, previous)
            return measured
    try:
        cases = reserve_panel_cases(reservation, binding, scenes, runtime, reader, measured)
        if measured:
            on = {name: row["on"] for name, row in measured["rows"].items()}
            result = reader.panel(pool, cases, on, confirmation=group == "confirmation", previous=measured["rows"])
        else:
            result = reader.panel(pool, cases, render(cases, alpha), confirmation=group == "confirmation")
        if list(result["rows"]) != list(cases):
            raise ValueError("Held-out measurement differs from the reserved cases")
        measured = dict(result, off={name: case["off"] for name, case in cases.items()})
        if clarity:
            verdict = clarity_panel(measured["rows"], policy, panel_size=panel_size)
            measured.update(studio_status=result["status"], studio_working=result["working"],
                            search_panel_size=panel_size, **verdict)
            if result["status"] != "pass" and measured["status"] == "pass":
                measured.update(status=result["status"], reason="studio_confirmation")
    except (OSError, RuntimeError) as error:
        # An outage has no new panel. Keep any earlier evidence for the next attempt.
        return dict(status="unmeasured", error_type=type(error).__name__)
    document = dict(raw=raw, alpha=alpha, binding=binding, measurement_sha256=digest(measured), **measured)
    save_measurement(bound, document)
    save_measurement(path, document)
    return measured


SEARCH_SUMMARY = ("search", "search_status", "trials", "damaged_strengths")
POLICY_SUMMARY = ("policy", "measurement_binding", "raw_trials", "working_counts", "reasons")
CLARITY_SUMMARY = ("clear_counts", "clear", "working")


def searched_setting(root, spec, raw, updates, profile, unit, reader, pool, render, previous_export, **options):
    panels = ("confirmation", "ranking")
    policy = strength_policy(**options)
    identity = dict(raw=raw["sha256"], sampler=asdict(profile), unit=unit,
                    scenes={group: spec[group] for group in ("search", *panels)})
    if policy is not None:
        identity["policy"] = policy
        identity.update(drawing_identity(reader))
    if previous_export is not None and previous_export.get("policy") != policy:
        raise ValueError("The published strength uses a different search policy")
    path = root / "verification" / str(updates) / "selection" / f"{digest(identity)}.json"
    summary = SEARCH_SUMMARY + (POLICY_SUMMARY if policy else ())
    if policy is not None and "minimum_effect" in policy:
        summary += CLARITY_SUMMARY
    if path.is_file():
        receipt = read(path)
        selection = receipt["selection"]
        if receipt["identity"] != identity or receipt["selection_sha256"] != digest(selection):
            raise ValueError("Held-out strength differs from its reservation")
    elif previous_export is not None and "confirmation" in previous_export:
        if previous_export["raw"]["sha256"] != raw["sha256"] or previous_export["updates"] != updates:
            raise ValueError("Published strength differs from the selected checkpoint")
        # Older exports already recorded the gain and search samples at the start of qualification.
        selection = dict(alpha=previous_export["alpha"],
                         groups=[group for group in panels if group in previous_export],
                         off=previous_export["samples"]["off"], on=previous_export["samples"]["on"],
                         search_status=previous_export.get("search_status"),
                         **{key: previous_export[key] for key in summary if key != "search_status"})
    else:
        cases = search_cases_for_run(root, reader, spec)
        found = search(root, render, pool, reader, updates, raw, cases, unit=unit, **options)
        if found["alpha"] is None:
            return found
        needs_confirmation = found["search"] > 0 and (found["working"] or found["search_status"] == "unmeasured")
        selection = dict(alpha=found["alpha"] * unit, groups=["confirmation"] if needs_confirmation else [],
                         off={name: row["off"] for name, row in cases.items()},
                         on={name: row["on"] for name, row in found["rows"].items()},
                         **{key: found[key] for key in summary})
    if policy is not None:
        # Replays also guard an interrupted publication or a restored export receipt.
        from particle_sliders.scalar_search import select_constant, verify_search
        probe_options, choose = scalar_options(policy)
        gain = select_constant(dict(selection["trials"]), **choose)
        verify_search(selection["trials"], gain, **probe_options, **choose)
        if gain is None or selection["alpha"] != gain * unit or selection["policy"] != policy:
            raise ValueError("Reserved native gain differs from its measured strength policy")
    groups = selection["groups"]
    if groups and "ranking" not in groups and os.environ.get("ANIMA_REGIME_MEASURE") == "1":
        groups.append("ranking")
    if groups:
        # Once held-out work begins, a missing exploratory reading cannot change its gain.
        save_measurement(path, dict(identity=identity, selection=selection, selection_sha256=digest(selection)))
    return selection


def export_searched(root, out, spec, fit_result, updates, rates, profile, teacher_count, pool, reader, unit=1.0,
                    *, previous_export=None, **options):
    """``unit`` is the gain at which the trained edit matches its teacher. The search walks multiples of it."""
    raw = fit_result["raw"]
    found = dict(alpha=None, search=None, trials=[], damaged_strengths=[])
    receipt = None
    try:
        with loaded(out.runtime, out, updates, raw) as render:
            found = searched_setting(root, spec, raw, updates, profile, unit, reader, pool, render, previous_export,
                                     **options)
            if found["alpha"] is None:
                if found.get("policy"):
                    raise Unmeasured("No measured strength met the search policy. No fallback slider was exported.")
                if found["damaged_strengths"] and len(found["damaged_strengths"]) == len(found["trials"]):
                    qualification = dict(status="failed", message="Every tested strength damaged at least one search image.")
                else:
                    qualification = dict(status="unmeasured", message="No tested strength had a complete intact comparison panel.")
            else:
                alpha, off, on = found["alpha"], found["off"], found["on"]
                measured = {}
                if found["search"] <= 0:
                    qualification = dict(status="no_effect", message="No intact tested strength improved the requested effect on average.")
                else:
                    qualification = dict(status="weak", message="The best measured strength showed a weak effect on the search scenes.")
                if found["groups"]:
                    clarity = "clear_counts" in found
                    for group in found["groups"]:
                        criteria = (dict(policy=found["policy"], panel_size=len(spec["search"]))
                                    if clarity and group == "confirmation" else {})
                        measured[group] = verify_panel(root, group, spec[group], out.runtime, raw, updates,
                                                       alpha, reader, pool, render, **criteria)
                    if clarity and measured["confirmation"]["status"] != "pass":
                        raise Unmeasured("Held-out confirmation did not establish a clear effect. No slider was exported.")
                    statuses = {result["status"] for result in measured.values()}
                    if statuses == {"pass"}:
                        qualification = dict(status="passed", message="The effect passed the held-out checks.")
                    elif "fail" in statuses:
                        qualification = dict(status="failed", message="The selected strength did not pass the held-out checks.")
                    else:
                        qualification = dict(status="unmeasured", message="The held-out effect could not be fully measured.")
                receipt = dict(vibe=spec["vibe"], version=VERSION, teachers=teacher_count, updates=updates,
                               step=updates, raw=raw, rates=rates, strength_mode="searched", qualification=qualification,
                               **export_fields(fit_result),
                               **({"sampling": asdict(profile)} if profile.mode == "non-turbo" else {}),
                               **{k: found[k] for k in SEARCH_SUMMARY + POLICY_SUMMARY + CLARITY_SUMMARY if k in found},
                               alpha=alpha, **({} if unit == 1 else {"strength_unit": unit}), **measured,
                               samples=dict(sheet=str(root / "slider" / "samples.jpg"), off=off, on=on))
    except Unmeasured as error:
        if options:
            raise
        qualification = dict(status="unmeasured", message="Strength search did not complete.", error_type=type(error).__name__)
    if receipt is not None:
        return export_slider(root, spec["vibe"], raw, alpha, updates,
                             lambda path: contact_sheet([(off[c], on[c]) for c in off], path), receipt)
    if previous_export is not None and qualification["status"] == "unmeasured":
        print("Strength search still unmeasured; keeping the saved slider and gain.", flush=True)
        return Path(previous_export["slider"])
    return export_fixed(root, out, spec, fit_result, updates, rates, profile, teacher_count,
                        diagnostics=dict(qualification=qualification, trials=found["trials"], search=None,
                                         damaged_strengths=found["damaged_strengths"]), unit=unit)


def training_targets(root):
    """Resume the recipe bound to frozen weights; a run without targets uses its winners."""
    migrated = root / VERSION
    directory = migrated if (migrated / "targets/index.json").is_file() else root
    index = directory / "targets/index.json"
    if index.is_file():
        layout = read(index)["identity"]["layout"]
        if layout == BLENDED_SCENE_LAYOUT:
            return directory, BLENDED_SCENE_METHOD
        if layout != SCENE_LAYOUT:
            # Preserve the original masked cache beside the newer whole-scene fit.
            directory = migrated
    return directory, SCENE_METHOD


def strength_settings(root):
    """Freeze opt-in settings for trainer resume, retained curves and re-verification."""
    grid = os.environ.get("ANIMA_REGIME_ALPHA_GRID")
    hillclimb = os.environ.get("ANIMA_REGIME_ALPHA_HILLCLIMB", "0")
    if hillclimb not in ("0", "1"):
        raise ValueError("ANIMA_REGIME_ALPHA_HILLCLIMB must be 0 or 1")
    options = dict(grid=None if grid is None else [float(item) for item in grid.split(",")],
                   hillclimb=hillclimb == "1")
    for key, parse in (("maximum", float), ("tolerance", float), ("minimum_effect", float),
                       ("minimum_clear", int), ("minimum_working", int)):
        value = os.environ.get("ANIMA_REGIME_ALPHA_" + key.upper())
        options[key] = None if value is None else parse(value)
    policy = strength_policy(**options)
    path = root / "alpha-search-policy.json"
    if path.is_file() and read(path) != policy:
        raise ValueError("The strength policy changed under this run. Use the original settings or a fresh run.")
    if policy is None:
        return {}
    if os.environ.get("ANIMA_REGIME_ALPHA_SEARCH") == "0":
        raise ValueError("The strength policy requires alpha search")
    if not path.is_file():
        if any((root / name).exists() for name in ("result.json", "verification", "curve", "slider")):
            raise ValueError("Use a fresh run to change the strength policy of a previous study")
        if policy.get("hillclimb") and any((root / name).exists() for name in
                                           ("teachers.json", "teachers-incomplete.json",
                                            "teacher-rounds.json", "search-scenes.json")):
            raise ValueError("Use a fresh run for effect-aware drawing checks")
        atomic_json(path, policy)
    return {key: policy[key] for key in options if key in policy}


def run(root, vibe, provider=None, *, verify_saved=False, architecture=None, preparing=False, panels=None,
        fit_context=None):
    teachers_only = os.environ.get("ANIMA_REGIME_TEACHERS_ONLY", "0")
    if teachers_only not in ("0", "1"):
        raise ValueError("ANIMA_REGIME_TEACHERS_ONLY must be 0 or 1")
    if teachers_only == "1" and (verify_saved or architecture or preparing or panels is not None
                                 or os.environ.get("ANIMA_REGIME_CURVE")):
        raise ValueError("Teacher collection alone requires an ordinary written-scene run")
    policy = review_policy(root, frozen=bool(architecture or preparing or panels is not None))
    search_options = strength_settings(root)
    teaching_scenes, pairs = teaching_budget()
    if (teaching_scenes is not None or pairs is not None) and (architecture or panels is not None):
        raise ValueError("Custom teaching counts require an ordinary written-scene run")
    from lumen_studio.federated import QUALITY_FIRST_GOAL, Federation

    requested = os.environ.get("ANIMA_REGIME_CURVE")
    if policy and (verify_saved or requested) and not (root / "teachers.json").is_file():
        raise ValueError("Saved verification requires completed teacher review")
    historical = verify_saved or requested or any((root / name).exists() for name in
                                                  ("rates", VERSION + "/rates", "slider", "result.json"))
    federation = None
    if "ANIMA_FEDERATION_GOAL" in os.environ and not (verify_saved or requested or preparing):
        federation = Federation.from_environment()
    goal = federation.goal if federation is not None else None
    updates = int(os.environ.get("ANIMA_REGIME_UPDATES", goal.max_master_steps if goal else 448))
    if goal and updates != goal.max_master_steps:
        raise ValueError(f"{QUALITY_FIRST_GOAL} requires a master budget of {goal.max_master_steps}")
    horizon = max(updates, int(os.environ.get("ANIMA_REGIME_HORIZON", 1024)))
    cap = os.environ.get("ANIMA_REGIME_TEACHER_ROUNDS")
    attempts = int(cap) if cap is not None else None
    batch_size = int(os.environ.get("SLIDERS_VIBE_TEACHER_BATCH_SIZE", 8))
    if updates < 1 or batch_size < 1 or (attempts is not None and attempts < 1):
        raise ValueError("Update and teacher batch budgets must be positive")
    recipes = read(CODE.parents[1] / "configs/anima/study-recipes.json")["concepts"]
    recipe = next((v for k, v in recipes.items() if k.casefold() == vibe.casefold()), {})
    defaults = recipe.get("rates", dict(g=.00075, d=.009, particle=.03))
    rates = {k: float(os.environ.get("ANIMA_REGIME_" + k.upper() + "_LR", v)) for k, v in defaults.items()}
    if not all(math.isfinite(v) and v > 0 for v in rates.values()):
        raise ValueError("Optimizer rates must be finite and positive")
    delivery_policy = export_policy(root, historical=historical) if not preparing else None
    provider_path = root / "decision-provider.json"
    identity = provider_identity(provider)
    if provider_path.exists() and read(provider_path) != identity:
        raise ValueError("The decision provider changed under this run")
    atomic_json(provider_path, identity)
    from lumen_studio.model_profiles import model_profile
    from lumen_studio.provenance import model_identity
    profile = model_profile(MODEL)
    model = model_identity(MODEL)
    model_receipt = root / "training-model.json"
    if model_receipt.exists():
        from lumen_studio.provenance import checkpoint_identity_accepted
        saved_model = read(model_receipt)
        if saved_model != model and not ((requested or verify_saved) and checkpoint_identity_accepted(saved_model, model)):
            raise ValueError("Training model or sampling profile changed under this run")
    elif profile.mode != "turbo" and any((root / name).exists() for name in
                                        ("spec.json", "prompt-rewrites", "teachers.json", "targets")):
        raise ValueError("Choose a fresh run directory for the non-Turbo model")
    if not model_receipt.exists():
        atomic_json(model_receipt, model)
    training_root, scene_method = training_targets(root)
    built = training_root / "targets/index.json"
    atomic_json(root / "teacher-target.json", {"method": scene_method})
    if panels is not None:
        spec = read(root / "spec.json")
    elif architecture and vibe == comparison_inputs.PHRASE:
        spec = comparison_inputs.catalog_spec(CODE.parents[1])
        if (root / "spec.json").exists() and read(root / "spec.json") != spec:
            raise ValueError("Catalog scenes differ from the frozen specification")
        atomic_json(root / "spec.json", spec)
    else:
        spec = current_spec(root, vibe, provider, sampling_profile=profile, model_dir=MODEL,
                            **({} if teaching_scenes is None else {"teaching_scenes": teaching_scenes}))
    if search_options.get("minimum_working") and search_options["minimum_working"] > len(spec["search"]):
        raise ValueError("Minimum working scene count exceeds the search panel")
    if search_options.get("minimum_clear") and search_options["minimum_clear"] > len(spec["search"]):
        raise ValueError("Minimum clear scene count exceeds the search panel")
    asked = edits.questions(spec, questions.build(vibe))
    question_path = root / "scene-questions.json"
    if question_path.exists() and read(question_path) != asked:
        raise ValueError("The scoring questions changed under this run")
    atomic_json(question_path, asked)
    ordinary = {} if architecture else dict(training_formulation=study_formulation(training_root))
    rt = open_runtime(checkpointing=not (verify_saved or requested), **ordinary)
    try:
        if rt.identity != model:
            raise ValueError("Loaded runtime differs from the selected training model")
        effect = asked["effect"]
        out = Outputs(root, rt, vibe, effect["questions"]["effect"], objective=MATCHED_GAIN)
        out.score_state = effect["state"]
        out.judge = StudyJudge(root / "readings", vibe, provider)
        out.integrity = FrameIntegrity(root / "readings", scene=True)
        out.integrity.judge = out.judge
        drawing_options = {"intended_effect": vibe} if search_options.get("hillclimb") else {}
        out.drawing = DrawingReader(root / "readings" / "drawing", provider=provider, **drawing_options)
        bind_drawing_reader(root, out.drawing)
        if not requested and not (root / "teachers.json").is_file():
            calibration = out.integrity.calibrate()
            atomic_json(root / "integrity-calibration.json", calibration)
            if not calibration["passed"]:
                raise Unmeasured("Structural detector did not pass its calibration fixtures")
        def rewrite_off(scene, rejected):
            return rewrite_baseline(root, spec, scene, rejected, provider=provider)

        reader = SceneReader(out, asked, rewrite_off=None if spec.get("catalog") else rewrite_off)
        if panels is not None:
            reader.frozen_cases = panels
        with ThreadPoolExecutor(24) as pool:
            if policy and (verify_saved or requested):
                collect(out, spec, pool, reader, attempts, provider=provider, batch_size=batch_size, limit=pairs)
            if verify_saved:
                saved = read(root / "result.json")
                step, rates = saved["updates"], saved["rates"]
                if saved["vibe"] != vibe or not built.is_file():
                    raise ValueError("Saved verification requires the original phrase and frozen targets")
                result = checkpoint(root, training_root, step, rates, for_selection=True)
                if result["raw"]["sha256"] != saved.get("training_raw", saved["raw"])["sha256"]:
                    raise ValueError("Published slider differs from the selected checkpoint")
                if (delivery_policy == EXPORT_V2) != ("export_v2" in saved):
                    raise ValueError("Published slider differs from the training export policy")
                if "export_v2" in saved:
                    verify_retained_delivery(root, saved["slider"], saved, parent=result["raw"]["path"])
                    result = dict(result, training_raw=result["raw"], export_v2=saved["export_v2"],
                                  raw=dict(saved["raw"], path=str(retained_delivery_path(root, saved))))
                unit = 1 / (read(built)["identity"]["field_recipe"].get("edit_scale") or 1)
                out.root = training_root
                export_searched(root, out, spec, result, step, rates, profile, len(read(root / "teachers.json")["kept"]),
                                pool, reader, unit, previous_export=saved, **search_options)
                if training_root != root:
                    expose_targets(root, training_root / "targets")
                return
            if requested:
                out.root = training_root
                if not built.is_file():
                    raise ValueError("Retained checkpoint evaluation requires the frozen target index")
                unit = 1 / (read(built)["identity"]["field_recipe"].get("edit_scale") or 1)
                choice = training_root / f"regime-rates-{updates}.json"
                selected_rates = read(choice)["rates"] if choice.is_file() else None
                checkpoints = [(step, checkpoint(root, out.root, step, selected_rates, for_selection=True)["raw"])
                               for step in (int(value) for value in requested.split(","))]
                search_cases = search_cases_for_run(root, reader, spec)
                ranking = reader.baseline_cases(spec["ranking"])
                for step, raw in checkpoints:
                    with loaded(rt, out, step, raw) as render:
                        found = search(root, render, pool, reader, step, raw, search_cases, unit=unit, **search_options)
                        alpha = found["alpha"] * unit if found["alpha"] is not None else None
                        ranked = (reader.panel(pool, ranking, render(ranking, alpha))
                                  if alpha is not None else dict(score=None, working=0, rows={}))
                    curve = root / "curve"
                    if unit != 1:
                        # Keep the earlier curve measured on an unscaled search grid replayable.
                        curve = curve / "guided"
                    atomic_json(curve / f"{step}.json", dict(found, step=step, raw=raw, alpha=alpha,
                                **({"strength_unit": unit} if unit != 1 else {}),
                                ranking=ranked["score"], working=ranked["working"], rows=ranked["rows"]))
                return
            teachers = (read(root / "teachers.json") if panels is not None else
                        collect(out, spec, pool, reader, attempts, provider=provider, batch_size=batch_size, limit=pairs))
            if policy and panels is None:
                from lumen_studio.teacher_gallery import write_review_gallery
                write_review_gallery(root, teachers)
            if teachers_only == "1":
                print(f"Collected {len(teachers['kept'])} teachers. Resume without --teachers-only to train.", flush=True)
                return
            out.root = training_root
            if built.exists():
                edit_scale = read(built)["identity"]["field_recipe"].get("edit_scale")
            else:
                # A guided sampler multiplies the conditional edit by CFG. Teach the edit at that drawn size,
                # so the trainer sees it as large as Turbo's. ANIMA_REGIME_GUIDED_TARGETS=0 keeps the raw edit.
                edit_scale = profile.cfg if (profile.cfg != 1 and os.environ.get("ANIMA_REGIME_GUIDED_TARGETS") != "0") else None
            cache = add_boss_scenes(rt, None, out.root / "targets", teachers["kept"],
                                    variation=spec.get("catalog") or "vibe-" + digest(dict(vibe=vibe, kept=sorted(teachers["kept"])))[:16],
                                    whole_scene=True, scene_method=scene_method, **({} if edit_scale is None else {"edit_scale": edit_scale}))
            if preparing:
                cases = reader.baseline_cases([s for group in ("search", "confirmation", "ranking") for s in spec[group]])
                atomic_json(root / "comparison-panels.json", cases)
                return
            # The constant gain that reproduces the taught edit. Guided targets are taught at CFG times the raw edit.
            unit = 1 / (edit_scale or 1)
            # Time the same boundary for native and federated runs, including
            # previews and worker startup but excluding the final strength search.
            with fit_context if fit_context is not None else nullcontext():
                rates, fit_result = fit(out, cache, spec["watched"], rates, updates, horizon, pool, reader,
                                        architecture=architecture, federation=federation,
                                        **({} if unit == 1 else {"unit": unit}))
            if "federated" in fit_result:
                updates = fit_result["step"]
            delivery = calibrated_raw(root, rt, cache, fit_result["raw"], policy=delivery_policy)
            fit_result = dict(fit_result, **delivery)
            if os.environ.get("ANIMA_REGIME_ALPHA_SEARCH") == "0":
                weights = export_fixed(root, out, spec, fit_result, updates, rates, profile, len(teachers["kept"]),
                                       **({} if unit == 1 else {"unit": unit}))
            else:
                weights = export_searched(root, out, spec, fit_result, updates, rates, profile, len(teachers["kept"]),
                                          pool, reader, **({} if unit == 1 else {"unit": unit}), **search_options)
            if out.root != root:
                expose_targets(root, out.root / "targets")
            print(vibe, "slider", weights, flush=True)
    finally:
        rt.close()


def run_locked(*, provider=None, verify_saved=False):
    phrase = " ".join(sys.argv[1:]).strip()
    if not phrase:
        raise SystemExit("Name the vibe")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "regime.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recover_publication(ROOT)
        architecture = os.environ.get("ANIMA_COMPARISON_ARCHITECTURE")
        if not architecture:
            run(ROOT, phrase, provider, verify_saved=verify_saved)
            return
        review_policy(ROOT, frozen=True)
        from lumen_studio.comparison import ARCHITECTURES
        from lumen_studio.provenance import model_identity
        if architecture not in ARCHITECTURES:
            raise ValueError("Unknown Anima comparison target")
        product = CODE.parents[1]
        binding = dict(protocol="anima-cycle28-v1", model=model_identity(MODEL),
                       vibe=phrase, catalog=(digest(comparison_inputs.catalog_spec(product))
                                             if phrase == comparison_inputs.PHRASE else None),
                       provider=provider_identity(provider),
                       regime=file_hash(CODE / "regime.py"), panels=file_hash(CODE / "comparison_inputs.py"),
                       settings={k: v for k, v in os.environ.items() if k.startswith("ANIMA_REGIME_")},
                       teacher_batch=os.environ.get("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "8"))
        shared, identity = comparison_inputs.shared_inputs(
            Path(os.environ["ANIMA_COMPARISON_INPUTS"]), binding,
            lambda directory: run(directory, phrase, provider, architecture=architecture, preparing=True))
        panels = comparison_inputs.bind_inputs(ROOT, shared, identity, architecture)
        run(ROOT, phrase, provider, verify_saved=verify_saved, architecture=architecture, panels=panels)


if __name__ == "__main__":
    run_locked(provider=globals().get("training_provider"))

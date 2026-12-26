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
from lumen_studio.model_profiles import sampling
from lumen_studio.particles import ParticleAdapter
from lumen_studio.paired_profile import study_formulation
from lumen_studio.study.boss_targets import (
    BLENDED_SCENE_LAYOUT, BLENDED_SCENE_METHOD, SCENE_LAYOUT, SCENE_METHOD, add_boss_scenes,
)
from lumen_studio.study.judge import StudyJudge, provider_identity
from lumen_studio.study.objectives import MATCHED_GAIN
from lumen_studio.study.outputs import Outputs, Unmeasured, read
from lumen_studio.study.scalar_search import search_constant
from lumen_studio.study.training import arm_path, train
from lumen_studio.study.working_score import DrawingReader
from lumen_studio.vibe_integrity import FrameIntegrity

import comparison_inputs
from campaign import MODEL, ROOT, open_runtime
from prompt_writer import current_spec, rewrite_baseline
import questions
from scene_score import SceneReader
from retained import checkpoint
from slider_export import export_slider, expose_targets, recover_publication
from teacher_budget import teaching_budget
from teacher_extension import load_extension, next_scenes
from teacher_selection import (
    LIMIT, MAX_NEUTRAL_SCORE, MIN_VIBE_SCORE, adaptive_selection, admit_reading, select_teachers, unmeasured_attempt,
)

VERSION = "matched-scene-v2"


def collect(out, spec, pool, reader, attempts=None, *, provider=None, batch_size=8, limit=None):
    limit = LIMIT if limit is None else limit
    scenes = {s["id"]: s for s in spec["teaching"]}
    selection = dict(protocol=VERSION, metric="boss", minimum_score=MIN_VIBE_SCORE,
                     max_neutral_score=MAX_NEUTRAL_SCORE, limit=limit, teaching=digest(spec["teaching"]))
    root = out.root
    extension = load_extension(root, selection["teaching"])
    for batch in extension["batches"]:
        scenes.update((scene["id"], scene) for scene in batch["scenes"])
    path, progress = root / "teachers.json", root / "teacher-rounds.json"
    receipts = [read(p) for p in (path, progress, root / "teachers-incomplete.json") if p.exists()]
    prior = next((doc for doc in receipts if doc.get("selection") == selection), receipts[0] if receipts else {})
    if prior and prior["vibe"] != spec["vibe"]:
        raise ValueError("Teacher rounds belong to a different phrase")
    rounds = prior.get("record", [])
    starts = prior.get("starting_images", [])
    awaiting = prior.get("unmeasured_starts", [])
    admission = prior.get("admission")
    if admission is not None and admission["batch_size"] != batch_size:
        raise ValueError("Teacher admission batch size changed across continuation")
    retained = prior.get("kept") if admission is not None else None

    def starting_status(baseline):
        if (baseline["structure"] == "unmeasured" or baseline["effect"] is None or baseline["broken"] is None):
            return "unmeasured"
        if baseline["structure"] != "pass" or baseline["effect"] > MAX_NEUTRAL_SCORE or baseline["broken"] > .5:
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

    def selected():
        minimum_score = admission["minimum_score"] / 100 if admission is not None else MIN_VIBE_SCORE
        return select_teachers(rounds, scenes, limit=limit, minimum_score=minimum_score, retained=retained)

    def receipt(kept):
        result = dict(vibe=spec["vibe"], selection=selection, record=rounds, kept=kept,
                      starting_images=starts, unmeasured_starts=awaiting)
        if admission is not None:
            result["admission"] = admission
        return result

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
    if attempts is None and admission is None:
        admission = dict(batch_size=batch_size, attempts=0, admitted=0, minimum_score=round(MIN_VIBE_SCORE * 100),
                         changes=[])
    attempt = max((row.get("attempt", 0) for row in (*rounds, *starts, *awaiting)), default=-1) + 1
    if pending:
        atomic_json(progress, receipt(kept))
        # An unresolved image in an otherwise measured round can be a persistent ambiguity.
        # A completely unanswered last round is the outage that originally paused collection.
        latest = [row for row in rounds if row.get("attempt", 0) == attempt - 1]
        if len(kept) < limit and latest and all(unmeasured_attempt(row) for row in latest):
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
        if pause_on_outage and len(starts) < limit - len(kept) and all(unmeasured_attempt(row) for row in rows):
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
            if all(unmeasured_attempt(row) for row in rows):
                raise Unmeasured("Teacher treatments were unmeasured; resume to retry the saved images")
            print(f"Teacher round {attempt}: {len(kept)}/{limit} scenes qualified", flush=True)
            continue
        if attempts is not None and attempt >= attempts:
            break

        staged = {row["scene"] for row in starts}
        unavailable = set(kept) | staged
        if attempts is None:
            unavailable.update(row["scene"] for row in (*rounds, *awaiting))
        gap = needed - len(starts)
        candidates = [scene for scene in spec["teaching"] if scene["id"] not in unavailable][:gap]
        if not candidates and spec.get("catalog"):
            raise Unmeasured("Catalog exhausted before enough teachers passed the app's admission checks")
        if not candidates:
            candidates = next_scenes(root, spec, scenes, kept, attempt, limit - len(starts), extension,
                                     provider, sampling(getattr(out, "runtime", None)))
            scenes.update((scene["id"], scene) for scene in candidates)
        rows, readings = [], []
        for scene in candidates:
            seed = scene["seed"] if spec.get("catalog") else scene["seed"] + 104729 * attempt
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
    atomic_json(path, result)
    return result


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


def search(root, render, pool, reader, step, raw, cases, unit=1.0):
    binding = digest(dict(protocol=VERSION, raw=raw["sha256"], cases=cases, **({} if unit == 1 else {"unit": unit})))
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

    trials = {}
    damaged = set()

    def broken(doc):
        return any(row.get("candidate_structure") == "fail" for row in doc.get("rows", {}).values())

    def trial(alpha):
        if alpha in trials:
            return trials[alpha]
        path = probe_path(alpha)
        doc = read(path) if path.is_file() else {}
        if doc and doc["alpha"] != alpha:
            raise ValueError(f"Strength differs from its saved probe at {path}")

        if score(doc) is None and not broken(doc):
            try:
                doc = reader.panel(pool, cases, render(cases, alpha * unit))
            except (OSError, RuntimeError) as error:
                doc = dict(status="unmeasured", error_type=type(error).__name__)
            save_measurement(path, dict(alpha=alpha, **doc))
        if broken(doc):
            damaged.add(alpha)
        trials[alpha] = score(doc)
        return trials[alpha]

    # Replay the same walk after an interruption. A durable score or structural failure
    # is a cache hit. A missing reading gets one new attempt per invocation.
    search_constant(trial)
    for path in sorted(folder.glob("0x*.json")):
        trial(float.fromhex(path.stem))  # Keep extra strengths measured by older searches.
    eligible = [a for a, value in trials.items() if value is not None]
    alpha = max(eligible, key=lambda a: (trials[a], -a), default=None)
    best = read(probe_path(alpha)) if alpha is not None else {}
    selection = dict(alpha=alpha, search=trials.get(alpha), trials=sorted(trials.items()),
                     working=best.get("working"), search_status=best.get("status"),
                     rows=best.get("rows", {}), damaged_strengths=sorted(damaged))
    save_measurement(folder / "selection-effect-max-v2.json", dict(binding=binding, selection=selection))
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
             and row["effect"] <= MAX_NEUTRAL_SCORE}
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
    if any(pair["strength"] != unit for pair in pairs):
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
                   step=updates, raw=raw, rates=rates, alpha=unit, strength_mode="fixed",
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


def verify_panel(root, group, scenes, runtime, raw, step, alpha, reader, pool, render):
    path = root / "verification" / str(step) / f"{group}.json"
    binding = digest(dict(protocol="matched-panel-v1", group=group, scenes=scenes, raw=raw["sha256"],
                          runtime=runtime.identity, alpha=alpha, questions=reader.questions,
                          provider=read(root / "decision-provider.json")))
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
    except (OSError, RuntimeError) as error:
        # An outage has no new panel. Keep any earlier evidence for the next attempt.
        return dict(status="unmeasured", error_type=type(error).__name__)
    document = dict(raw=raw, alpha=alpha, binding=binding, measurement_sha256=digest(measured), **measured)
    save_measurement(bound, document)
    save_measurement(path, document)
    return measured


def searched_setting(root, spec, raw, updates, profile, unit, reader, pool, render, previous_export):
    panels = ("confirmation", "ranking")
    identity = dict(raw=raw["sha256"], sampler=asdict(profile), unit=unit,
                    scenes={group: spec[group] for group in ("search", *panels)})
    path = root / "verification" / str(updates) / "selection" / f"{digest(identity)}.json"
    summary = ("search", "search_status", "trials", "damaged_strengths")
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
        found = search(root, render, pool, reader, updates, raw, cases, unit=unit)
        if found["alpha"] is None:
            return found
        needs_confirmation = found["search"] > 0 and (found["working"] or found["search_status"] == "unmeasured")
        selection = dict(alpha=found["alpha"] * unit, groups=["confirmation"] if needs_confirmation else [],
                         off={name: row["off"] for name, row in cases.items()},
                         on={name: row["on"] for name, row in found["rows"].items()},
                         **{key: found[key] for key in summary})
    groups = selection["groups"]
    if groups and "ranking" not in groups and os.environ.get("ANIMA_REGIME_MEASURE") == "1":
        groups.append("ranking")
    if groups:
        # Once held-out work begins, a missing exploratory reading cannot change its gain.
        save_measurement(path, dict(identity=identity, selection=selection, selection_sha256=digest(selection)))
    return selection


def export_searched(root, out, spec, fit_result, updates, rates, profile, teacher_count, pool, reader, unit=1.0,
                    *, previous_export=None):
    """``unit`` is the gain at which the trained edit matches its teacher. The search walks multiples of it."""
    raw = fit_result["raw"]
    found = dict(alpha=None, search=None, trials=[], damaged_strengths=[])
    receipt = None
    try:
        with loaded(out.runtime, out, updates, raw) as render:
            found = searched_setting(root, spec, raw, updates, profile, unit, reader, pool, render, previous_export)
            if found["alpha"] is None:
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
                    for group in found["groups"]:
                        measured[group] = verify_panel(root, group, spec[group], out.runtime, raw, updates,
                                                       alpha, reader, pool, render)
                    statuses = {result["status"] for result in measured.values()}
                    if statuses == {"pass"}:
                        qualification = dict(status="passed", message="The effect passed the held-out checks.")
                    elif "fail" in statuses:
                        qualification = dict(status="failed", message="The selected strength did not pass the held-out checks.")
                    else:
                        qualification = dict(status="unmeasured", message="The held-out effect could not be fully measured.")
                receipt = dict(vibe=spec["vibe"], version=VERSION, teachers=teacher_count, updates=updates,
                               step=updates, raw=raw, rates=rates, strength_mode="searched", qualification=qualification,
                               **({"sampling": asdict(profile)} if profile.mode == "non-turbo" else {}),
                               **{k: found[k] for k in ("search", "search_status", "trials", "damaged_strengths")},
                               alpha=alpha, **({} if unit == 1 else {"strength_unit": unit}), **measured,
                               samples=dict(sheet=str(root / "slider" / "samples.jpg"), off=off, on=on))
    except Unmeasured as error:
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


def run(root, vibe, provider=None, *, verify_saved=False, architecture=None, preparing=False, panels=None,
        fit_context=None):
    teaching_scenes, pairs = teaching_budget()
    if (teaching_scenes is not None or pairs is not None) and (architecture or panels is not None):
        raise ValueError("Custom teaching counts require an ordinary written-scene run")
    from lumen_studio.federated import QUALITY_FIRST_GOAL, Federation

    requested = os.environ.get("ANIMA_REGIME_CURVE")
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
    asked = questions.build(vibe)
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
        out.drawing = DrawingReader(root / "readings" / "drawing", provider=provider)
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
            if verify_saved:
                saved = read(root / "result.json")
                step, rates = saved["updates"], saved["rates"]
                if saved["vibe"] != vibe or not built.is_file():
                    raise ValueError("Saved verification requires the original phrase and frozen targets")
                result = checkpoint(root, training_root, step, rates, for_selection=True)
                if result["raw"]["sha256"] != saved["raw"]["sha256"]:
                    raise ValueError("Published slider differs from the selected checkpoint")
                unit = 1 / (read(built)["identity"]["field_recipe"].get("edit_scale") or 1)
                out.root = training_root
                export_searched(root, out, spec, result, step, rates, profile, len(read(root / "teachers.json")["kept"]),
                                pool, reader, unit, previous_export=saved)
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
                        found = search(root, render, pool, reader, step, raw, search_cases, unit=unit)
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
            if os.environ.get("ANIMA_REGIME_ALPHA_SEARCH") == "0":
                weights = export_fixed(root, out, spec, fit_result, updates, rates, profile, len(teachers["kept"]),
                                       **({} if unit == 1 else {"unit": unit}))
            else:
                weights = export_searched(root, out, spec, fit_result, updates, rates, profile, len(teachers["kept"]),
                                          pool, reader, **({} if unit == 1 else {"unit": unit}))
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

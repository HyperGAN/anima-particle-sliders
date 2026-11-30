"""Train a visual phrase from matched scenes, then calibrate and verify its final RAW."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
import fcntl
import math
import os
import sys

CODE = Path(__file__).resolve().parent
sys.path[:0] = [str(CODE), str(CODE.parent / "post-training")]

from lumen_studio.contracts import atomic_json, digest, file_hash
from lumen_studio.model_profiles import sampling
from lumen_studio.particles import ParticleAdapter
from lumen_studio.study.boss_targets import SCENE_LAYOUT, add_boss_scenes
from lumen_studio.study.judge import StudyJudge, provider_identity
from lumen_studio.study.objectives import MATCHED_GAIN
from lumen_studio.study.outputs import Outputs, Unmeasured, read
from lumen_studio.study.scalar_search import search_constant, verify_search
from lumen_studio.study.training import arm_path, train
from lumen_studio.study.working_score import DrawingReader
from lumen_studio.vibe_integrity import FrameIntegrity

from campaign import MODEL, ROOT, open_runtime
from prompt_writer import current_spec, rewrite_baseline
import questions
from scene_score import SceneReader
from slider_export import export_slider, expose_targets
from teacher_extension import load_extension, next_scenes
from teacher_selection import (
    LIMIT, MAX_NEUTRAL_SCORE, MIN_VIBE_SCORE, adaptive_selection, select_teachers,
)

VERSION = "matched-scene-v2"


def collect(out, spec, pool, reader, attempts=None, *, provider=None, batch_size=8):
    scenes = {s["id"]: s for s in spec["teaching"]}
    selection = dict(protocol=VERSION, metric="boss", minimum_score=MIN_VIBE_SCORE,
                     max_neutral_score=MAX_NEUTRAL_SCORE, limit=LIMIT, teaching=digest(spec["teaching"]))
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
    admission = prior.get("admission")
    if admission is not None and admission["batch_size"] != batch_size:
        raise ValueError("Teacher admission batch size changed across continuation")
    retained = prior.get("kept") if admission is not None else None

    def measure_rows(rows, *, retry=False):
        # Each neutral is read once, regardless of how many treatments share it.
        baselines = {id(row): pool.submit(reader.single, row["neutral"]) for row in rows}
        jobs = []
        for row in rows:
            baseline = baselines[id(row)].result()
            for option in row["options"]:
                if retry and option.get("reading_status") != "unmeasured":
                    continue
                if (baseline["structure"] != "pass" or baseline["effect"] is None
                        or baseline["effect"] > MAX_NEUTRAL_SCORE or baseline["broken"] is None
                        or baseline["broken"] > .5):
                    unknown = (baseline["structure"] == "unmeasured" or baseline["effect"] is None
                               or baseline["broken"] is None)
                    option.update(reading_status="unmeasured" if unknown else "rejected",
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
        return select_teachers(rounds, scenes, limit=LIMIT, minimum_score=minimum_score, retained=retained)

    def receipt(kept):
        result = dict(vibe=spec["vibe"], selection=selection, record=rounds, kept=kept)
        if admission is not None:
            result["admission"] = admission
        return result

    if path.exists() and prior is receipts[0] and prior.get("selection") == selection:
        if len(prior["kept"]) != LIMIT or prior["kept"] != selected():
            raise ValueError("Final teachers differ from their recorded admission decisions")
        return prior
    legacy = bool(prior) and prior.get("selection") != selection
    if legacy and prior.get("selection", {}).get("protocol") == VERSION:
        raise ValueError("The teaching specification changed under this run")
    pending = [row for row in rounds if legacy or any(
        o.get("reading_status") == "unmeasured" for o in row["options"])]
    if pending:
        measure_rows(pending, retry=not legacy)
    kept = selected()
    if attempts is None and admission is None:
        admission = dict(batch_size=batch_size, attempts=0, admitted=0, minimum_score=round(MIN_VIBE_SCORE * 100),
                         changes=[])
    result = receipt(kept)
    attempt = max((row.get("attempt", 0) for row in rounds), default=-1) + 1
    if pending:
        atomic_json(progress, result)
        # An unresolved image in an otherwise measured round can be a persistent ambiguity.
        # A completely unanswered last round is the outage that originally paused collection.
        last_options = (o for row in rounds if row.get("attempt", 0) == attempt - 1 for o in row["options"])
        if len(result["kept"]) < LIMIT and all(o["reading_status"] == "unmeasured" for o in last_options):
            raise Unmeasured("Saved teacher images are still unmeasured; resume to retry the same round")
    while len(result["kept"]) < LIMIT and (attempts is None or attempt < attempts):
        if attempt == 0 or (attempts is not None and not extension["batches"]):
            candidates = [s for s in scenes.values() if s["id"] not in result["kept"]]
        else:
            limit = LIMIT
            if admission is not None:
                remaining = admission["batch_size"] - admission["attempts"]
                limit = min(limit, len(kept) + remaining)
            candidates = next_scenes(root, spec, scenes, kept, attempt, limit, extension,
                                     provider, sampling(getattr(out, "runtime", None)))
            scenes.update((scene["id"], scene) for scene in candidates)
        rows = []
        for scene in candidates:
            seed = scene["seed"] + 104729 * attempt
            neutral = asdict(out.image(scene["neutral"], seed))
            options = [dict(t, image=asdict(out.image(t["positive"], seed))) for t in scene["treatments"]]
            rows.append(dict(scene=scene["id"], seed=seed, framing=scene["framing"], attempt=attempt,
                             neutral=neutral, options=options))
        measure_rows(rows)
        if admission is None:
            rounds.extend(rows)
            kept = selected()
        else:
            kept = adaptive_selection(admission, rounds, rows, scenes, kept, LIMIT)
        result = receipt(kept)
        atomic_json(progress, result)
        if all(o["reading_status"] == "unmeasured" for row in rows for o in row["options"]):
            raise Unmeasured("Teacher round was unmeasured; resume to retry the saved images")
        attempt += 1
        print(f"Teacher round {attempt}: {len(result['kept'])}/{LIMIT} scenes qualified", flush=True)
    if len(result["kept"]) < LIMIT:
        atomic_json(progress, result)
        raise RuntimeError(f"Only {len(result['kept'])}/{LIMIT} scenes qualified after {attempt} teacher rounds")
    atomic_json(path, result)
    return result


@contextmanager
def loaded(rt, out, step, raw):
    """Install one saved RAW and hand back a function that renders a panel at a constant alpha."""
    if file_hash(raw["path"]) != raw["sha256"]:
        raise ValueError("Retained RAW differs from the selected checkpoint")
    adapter = ParticleAdapter(rt.transformer).to(rt.device)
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


def search(root, render, pool, reader, step, raw, cases):
    binding = digest(dict(protocol=VERSION, raw=raw["sha256"], cases=cases))
    folder = root / "search" / f"{step}-{binding[:20]}"

    reservation = folder / "selection.json"

    def probe_path(alpha):
        return folder / (float(alpha).hex() + ".json")

    if reservation.exists():
        saved = read(reservation)
        if saved["binding"] != binding:
            raise ValueError("The selected alpha belongs to a different RAW or search panel")
        verify_search(saved["selection"]["trials"], saved["selection"]["alpha"])
        # Older searches recorded a refusal as a failed trial but wrote no probe receipt.
        if all(value is not None or probe_path(alpha).is_file() for alpha, value in saved["selection"]["trials"]):
            return saved["selection"]
        reservation.replace(folder / "selection-unmeasured-v1.json")

    def trial(alpha):
        path = probe_path(alpha)
        if path.exists():
            doc = read(path)
        else:
            doc = reader.panel(pool, cases, render(cases, alpha))
            if doc["status"] == "unmeasured":
                raise Unmeasured(f"Strength {alpha:g} was unmeasured; resume to retry this probe")
            atomic_json(path, dict(alpha=alpha, **doc))
        return doc["score"] if doc["status"] == "pass" else None

    trials = search_constant(trial)
    eligible = [a for a, v in trials.items() if v is not None and v > 0]
    if not eligible:
        raise Unmeasured("No intact strength produced a measured effect on the search scenes")
    alpha = max(eligible, key=lambda a: (trials[a], -a))
    selection = dict(alpha=alpha, search=trials[alpha], trials=list(trials.items()))
    atomic_json(reservation, dict(binding=binding, selection=selection))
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


def fit(out, cache, watched, rates, updates, horizon):
    choice = out.root / f"regime-rates-{updates}.json"
    if choice.exists():
        rates = read(choice)["rates"]
    else:
        cursors = list((out.root / "rates").glob("*/cursor.json"))
        if len(cursors) == 1:
            rates = read(cursors[0])["rates"]
        atomic_json(choice, dict(rates=rates, updates=updates, horizon=horizon))

    strength = 1.0
    gains = [strength] * sampling(out.runtime).steps

    def preview(raw, variation, owner):
        pairs = []
        with owner.scheduled(gains) if owner else nullcontext():
            for scene in watched:
                prompt, seed = scene["neutral"], scene["seed"]
                off = out.image(prompt, seed)
                on = out.image(prompt, seed, raw=raw.sha256, variation=variation, gains=gains)
                pairs.append(dict(case=scene["id"], seed=seed, strength=strength, off=asdict(off), on=asdict(on)))
        return pairs

    result = train(out, cache, {}, rates, updates, "fit", schedule_horizon=horizon,
                   observation_steps=[min(48, updates)], preview=preview)
    return rates, result


def export_fixed(root, out, spec, result, updates, rates, profile, teacher_count):
    raw = result["raw"]
    pairs = result.get("pairs", [])
    if any(pair["strength"] != 1.0 for pair in pairs):
        # A completed legacy fit may have used a different preview strength.
        scenes = {scene["id"]: scene for scene in spec["watched"]}
        cases = {pair["case"]: dict(prompt=scenes[pair["case"]]["neutral"], seed=pair["seed"])
                 for pair in pairs}
        try:
            with loaded(out.runtime, out, updates, raw) as render:
                images = render(cases, 1.0)
            pairs = [dict(pair, strength=1.0, on=images[pair["case"]]) for pair in pairs]
        except (OSError, RuntimeError):
            pairs = []
    off = {pair["case"]: pair["off"] for pair in pairs}
    on = {pair["case"]: pair["on"] for pair in pairs}
    receipt = dict(vibe=spec["vibe"], version=VERSION, teachers=teacher_count, updates=updates,
                   step=updates, raw=raw, rates=rates, alpha=1.0, strength_mode="fixed",
                   **({"sampling": asdict(profile)} if profile.mode == "non-turbo" else {}),
                   samples=dict(sheet=str(root / "slider" / "samples.jpg") if pairs else None, off=off, on=on))
    write_samples = None
    if pairs:
        def write_samples(path):
            contact_sheet([(off[case], on[case]) for case in off], path)
    return export_slider(root, spec["vibe"], raw, 1.0, updates, write_samples, receipt)


def run(root, vibe, provider=None):
    updates = int(os.environ.get("ANIMA_REGIME_UPDATES", 448))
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
        if read(model_receipt) != model:
            raise ValueError("Training model or sampling profile changed under this run")
    elif profile.mode != "turbo" and any((root / name).exists() for name in
                                        ("spec.json", "prompt-rewrites", "teachers.json", "targets")):
        raise ValueError("Choose a fresh run directory for the non-Turbo model")
    atomic_json(model_receipt, model)
    spec = current_spec(root, vibe, provider, sampling_profile=profile)
    asked = questions.build(vibe)
    question_path = root / "scene-questions.json"
    if question_path.exists() and read(question_path) != asked:
        raise ValueError("The scoring questions changed under this run")
    atomic_json(question_path, asked)
    rt = open_runtime(checkpointing=True)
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
        calibration = out.integrity.calibrate()
        atomic_json(root / "integrity-calibration.json", calibration)
        if not calibration["passed"]:
            raise Unmeasured("Structural detector did not pass its calibration fixtures")
        def rewrite_off(scene, rejected):
            return rewrite_baseline(root, spec, scene, rejected, provider=provider)

        reader = SceneReader(out, asked, rewrite_off=rewrite_off)
        with ThreadPoolExecutor(24) as pool:
            teachers = collect(out, spec, pool, reader, attempts, provider=provider, batch_size=batch_size)
            # A legacy FULL cannot resume on changed target tensors. Keep the old arm available for replay.
            target_index = root / "targets" / "index.json"
            if ((root / VERSION / "targets/index.json").is_file()
                    or target_index.exists() and read(target_index)["identity"]["layout"] != SCENE_LAYOUT):
                out.root = root / VERSION
            cache = add_boss_scenes(rt, None, out.root / "targets", teachers["kept"],
                                    variation="vibe-" + digest(dict(vibe=vibe, kept=sorted(teachers["kept"])))[:16],
                                    whole_scene=True)
            requested = os.environ.get("ANIMA_REGIME_CURVE")
            if not requested and os.environ.get("ANIMA_REGIME_ALPHA_SEARCH") != "1":
                rates, fit_result = fit(out, cache, spec["watched"], rates, updates, horizon)
                weights = export_fixed(root, out, spec, fit_result, updates, rates, profile, len(teachers["kept"]))
                if out.root != root:
                    expose_targets(root, out.root / "targets")
                print(vibe, "slider", weights, "fixed strength 1.0", flush=True)
                return
            search_cases = reader.baseline_cases(spec["search"])
            atomic_json(root / "search-scenes.json", search_cases)
            if requested:
                choice = out.root / f"regime-rates-{updates}.json"
                chosen = read(choice)["rates"] if choice.exists() else rates
                checkpoints = retained_curve(arm_path(out.root, chosen) / "fit", requested)
                ranking = reader.baseline_cases(spec["ranking"])
                for step, raw in checkpoints:
                    with loaded(rt, out, step, raw) as render:
                        found = search(root, render, pool, reader, step, raw, search_cases)
                        ranked = reader.panel(pool, ranking, render(ranking, found["alpha"]))
                    atomic_json(root / "curve" / f"{step}.json", dict(step=step, raw=raw, **found,
                                ranking=ranked["score"], working=ranked["working"], rows=ranked["rows"]))
                return
            ranking = reader.baseline_cases(spec["ranking"])
            confirmation = reader.baseline_cases(spec["confirmation"])
            rates, fit_result = fit(out, cache, spec["watched"], rates, updates, horizon)
            raw = fit_result["raw"]
            with loaded(rt, out, updates, raw) as render:
                found = search(root, render, pool, reader, updates, raw, search_cases)
                alpha = found["alpha"]
                shown = search_cases | ranking
                on = render(shown, alpha)
                measured = {}
                groups = {"confirmation": confirmation}
                if os.environ.get("ANIMA_REGIME_MEASURE") == "1":
                    groups["ranking"] = ranking
                for group, cases in groups.items():
                    images = {c: on[c] for c in cases} if group == "ranking" else render(cases, alpha)
                    result = reader.panel(pool, cases, images, confirmation=group == "confirmation")
                    measured[group] = dict(result, off={c: v["off"] for c, v in cases.items()})
                    atomic_json(root / "verification" / str(updates) / f"{group}.json",
                                dict(raw=raw, alpha=alpha, **measured[group]))
                    if result["status"] != "pass":
                        raise Unmeasured(f"Slider failed {group}: {result['status']}, score {result['score']}")
            result = dict(vibe=vibe, version=VERSION, teachers=len(teachers["kept"]), updates=updates, step=updates,
                          raw=raw, rates=rates, **({"sampling": asdict(profile)} if profile.mode == "non-turbo" else {}), **found, **measured,
                          samples=dict(sheet=str(root / "slider" / "samples.jpg"),
                                       off={c: v["off"] for c, v in shown.items()}, on=on))
            weights = export_slider(root, vibe, raw, alpha, updates, lambda path:
                                    contact_sheet([(v["off"], on[c]) for c, v in shown.items()], path), result)
            if out.root != root:
                expose_targets(root, out.root / "targets")
            print(vibe, "slider", weights, "alpha", alpha, "confirmation", measured["confirmation"]["score"], flush=True)
    finally:
        rt.close()


if __name__ == "__main__":
    phrase = " ".join(sys.argv[1:]).strip()
    if not phrase:
        raise SystemExit("Name the vibe")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "regime.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(ROOT, phrase, globals().get("training_provider"))

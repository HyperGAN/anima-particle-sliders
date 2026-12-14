"""Checkpointed stock ParticleGAN training with effect-only selection and a separate failure gate."""

from contextlib import ExitStack
from dataclasses import asdict
import fcntl
import json
import math
import os
from pathlib import Path
import time
from uuid import uuid4

import torch
from particle_sliders.engine import PG_VERSION
from lumen_studio_scoped import open_training, open_inference
from lumen_studio_scoped.training import Checkpoint, file_pin
from ..comparison import V2
from ..joint_critic import JOINT, JOINT2, JOINT_SIGMA
from ..paired_profile import (
    CYCLE28_FORMULATION, DEFAULT_FORMULATION, JOINT_1600_FORMULATION, options as paired_options, study_formulation,
)
from ..model_profiles import sampling
from ..contracts import atomic_json, digest
from ..vibe_integrity import complete_ambiguity
from .boss_targets import BLENDED_SCENE_LAYOUT, SCENE_LAYOUT
from .outputs import Unmeasured, read
from .objectives import BOUND, MATCHED_GAIN, bound_protocol, selection_score
from .scalar_search import search_constant, verify_search


class Catastrophe(RuntimeError):
    pass


@torch.no_grad()
def check_native_cache(runtime, cache, request):
    expected = dict(
        model_identity=runtime.identity,
        cache_fingerprint=cache.index["fingerprint"],
        response_shape=list(cache[0]["positive"].shape),
    )
    if request != expected:
        return False
    offset = 0
    with runtime.mixer.scales({}):
        for index, shard in enumerate(cache.index["shards"]):
            row = cache[offset + (index * 7 + 3) % shard["count"]]
            latent = row["latent"].to(runtime.device)
            neutral = None
            for side in ("neutral", "positive"):
                embedding = runtime.encode(row["row"][side])
                prediction = runtime.predict(latent, row["timestep"], embedding)
                if side == "neutral":
                    neutral = prediction
                elif cache.index["identity"].get("layout") in ("final-boss/late-cues-v1", BLENDED_SCENE_LAYOUT, SCENE_LAYOUT):
                    from .boss_targets import field_context, target_field
                    context = field_context(runtime, cache.index["identity"]["field_recipe"], cache.directory,
                                            row["row"], latent.shape[-2:])
                    prediction = target_field(runtime, row, neutral, prediction, context)
                if not torch.equal(prediction.cpu(), row[side]):
                    return False
            offset += shard["count"]
    return True


def resolve_rates(game, expected):
    roles = {}
    for group in game.opt_g.param_groups:
        bank = any(parameter is game.prior.z for parameter in group["params"])
        if bank and len(group["params"]) != 1:
            raise ValueError(
                "Particle table shares an optimizer group with generator weights"
            )
        roles.setdefault("particle" if bank else "g", set()).add(group["lr"])
    roles["d"] = {group["lr"] for group in game.opt_d.param_groups}
    for role, rate in expected.items():
        if len(roles.get(role, ())) != 1 or not math.isclose(
            next(iter(roles[role])), rate, rel_tol=1e-12
        ):
            raise ValueError(f"Actual optimizer {role} rate differs from {rate}")
    return {name: next(iter(values)) for name, values in roles.items()}


def arm_path(root, rates):
    return root / "rates" / digest(rates)[:20]


def panel_needs_reading(panel):
    """An unanswered judge can recover. A complete but ambiguous verdict is final."""
    if panel.get("status") != "unmeasured":
        return False
    pairs = panel.get("pairs")
    if not pairs:
        return True  # Older summaries may have no per-case readings.
    needs_effect = not panel.get("integrity_only") and panel.get("objective") not in BOUND
    for pair in pairs:
        integrity = pair["on"]["integrity"]
        if integrity["status"] == "unmeasured" and not complete_ambiguity(integrity):
            return True
        if needs_effect and pair.get("gain") is None:
            return True
    return False


def save_panel(path, previous, result):
    if previous != result:
        if previous is not None:
            atomic_json(path.parent / "history" / f"{path.stem}-{digest(previous)}.json", previous)
        atomic_json(path, result)


def screen_step(budget):
    """The screening endpoint is a quarter of the budget, with at least one update."""
    return max(1, budget // 4)


def recover_pending(arm, previous, *, through_step=None):
    """Return the cursor and whether its published FULL still needs a commit.

    The caller holds the arm's writer lock. An intent without a FULL leaves the
    committed cursor in charge. A published FULL advances it exactly once.
    """
    intent = arm / "pending-update.json"
    if not intent.exists():
        return previous, False
    pending = read(intent)
    step = pending["step"]
    output = Path(pending["output"])
    if (not output.resolve().is_relative_to((arm / "attempts").resolve())
            or output.name != f"FULL{step:06d}.pt"):
        raise ValueError("Invalid pending checkpoint path")
    if previous and previous["step"] == step:
        if asdict(file_pin(output)) != previous["full"]:
            raise ValueError("Pending transaction differs from the committed FULL")
        intent.unlink()
        return previous, False
    if (not previous or previous["step"] + 1 != step
            or previous["full"] != pending["base"]):
        raise ValueError("Pending update differs from committed cursor")
    if through_step is not None and step > through_step:
        # A historical observation reads an earlier committed RAW. Leave the
        # later intent and its FULL for the fit that actually needs this step.
        return previous, False
    receipt = arm / "updates" / f"{step:06d}.json"
    if output.is_file():
        pin = asdict(file_pin(output))
        # A federated FULL is published only after its matching HyperGAN
        # state has been journaled. Never recover only half of the step.
        federation = {}
        if ("federated" in previous) != ("federated" in pending):
            raise ValueError("Pending FULL has inconsistent federation state")
        if "federated" in previous:
            federation["federated"] = pending["federated"]
        if receipt.is_file():
            row = read(receipt)
            if (row["step"] != step or row["full"] != pin or row["rates"] != previous["rates"]
                    or row.get("federated") != pending.get("federated")):
                raise ValueError("Pending FULL disagrees with its update receipt")
            if "raw" in row and asdict(file_pin(row["raw"]["path"])) != row["raw"]:
                raise ValueError("Recovered RAW differs from its update receipt")
            return row, True
        return dict(step=step, full=pin, rates=previous["rates"], **federation), True
    if receipt.exists() or any(output.parent.glob(f"RAW{step:06d}.*")):
        raise Unmeasured("An update receipt or RAW exists but its FULL is missing")
    if asdict(file_pin(previous["full"]["path"])) != previous["full"]:
        raise ValueError("Last committed FULL differs before recovery")
    # Record the abandoned in-memory attempt with its original destination. A
    # fresh attempt starts at the exact committed model, optimizer, bank and RNG.
    # No completed checkpoint is replayed or counted twice.
    archive = output.parent / f"interrupted-{step:06d}.json"
    note = dict(status="no-published-FULL", in_memory_completion="unknown", intent=pending)
    if archive.exists() and read(archive) != note:
        raise ValueError("Conflicting interrupted transaction receipt")
    atomic_json(archive, note)
    intent.unlink()
    return previous, False


def train(
    outputs,
    cache,
    panels,
    rates,
    budget,
    phase,
    *,
    schedule_horizon=None,
    always_check_rates=False,
    observation_steps=(),
    preview=None,
    parent=None,
    seed=1,
    parent_full=None,
    architecture=None,
    federation=None,
):
    """A 1/4-horizon LR screen can be continued from exactly the committed FULL.

    With ``parent``, the first entry forks that trained RAW into a separate cohort
    and the budget counts the additional updates. Later entries resume the child.
    """
    arm = arm_path(outputs.root, rates)
    arm.mkdir(parents=True, exist_ok=True)
    with (arm / "writer.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _train(outputs, cache, panels, rates, budget, phase, schedule_horizon,
                      always_check_rates, observation_steps, preview, parent, seed, parent_full, architecture,
                      federation)


def check_failed_arm(arm):
    marker = arm / "failure.json"
    if marker.is_file():
        raise Catastrophe(str(marker))
    # A process can exit after publishing a qualified panel but before writing
    # its stop marker. Reconcile that gap before opening an optimizer or export.
    receipts = [p for directory in ("screen", "fit", "fit-screen") for p in (arm / directory).glob("*.json")
                if p.stem.isdecimal()]
    final = arm / "fit-rate-panel.json"
    if final.is_file():
        receipts.append(final)
    for path in receipts:
        row = read(path)
        if row.get("status") == "fail":
            if file_pin(row["raw"]["path"]) != Checkpoint(**row["raw"]):
                raise ValueError(f"Failed panel differs from its retained RAW at {path}")
            phase = path.parent.name if path.parent.name in ("screen", "fit") else "fit-rate-panel"
            if path == final:
                step = next((int(p.stem) for p in (arm / "updates").glob("*.json")
                             if p.stem.isdecimal() and read(p).get("raw") == row["raw"]), None)
            else:
                step = int(path.stem)
            atomic_json(marker, dict(step=step, phase=phase, result=row))
            raise Catastrophe(str(marker))


def _train(outputs, cache, panels, rates, budget, phase, schedule_horizon,
           always_check_rates, observation_steps, preview, parent=None, seed=1, parent_full=None, architecture=None,
           federation=None):
    rt = outputs.runtime
    dest = arm_path(outputs.root, rates)
    cursor = dest / "cursor.json"
    check_failed_arm(dest)
    previous = read(cursor) if cursor.exists() else None
    variation = cache.index["identity"]["variation"]
    if type(budget) is not int or budget < 1:
        raise ValueError("Training budget must be a positive integer")
    if phase not in ("screen", "fit"):
        raise ValueError("Training phase must be screen or fit")
    cut = screen_step(budget)
    end = cut if phase == "screen" else budget
    milestones = {max(1, end * part // 4) for part in range(1, 5)}
    if any(type(n) is not int or not 0 < n <= end for n in observation_steps):
        raise ValueError("Extra observation steps must be within the training budget")
    milestones = set(milestones).union(observation_steps)

    explicit_comparison = architecture is not None
    if not explicit_comparison:
        formulation = study_formulation(outputs.root, fork=parent is not None)
        if formulation == DEFAULT_FORMULATION:
            architecture = JOINT2
        elif formulation == JOINT_1600_FORMULATION:
            architecture = JOINT
        elif formulation == CYCLE28_FORMULATION:
            architecture = V2

    if federation is not None and (
        architecture != JOINT2 or explicit_comparison or phase != "fit" or parent is not None
        or sampling(rt).mode != "turbo"
    ):
        raise ValueError("Federation requires an ordinary Anima Turbo Joint2 fit")
    goal = federation.goal if federation is not None else None
    if goal is not None and budget != goal.max_master_steps:
        raise ValueError("Training budget must match the federation goal maximum")

    def stop_reason(row):
        if not row:
            return None
        record = row.get("federated", {})
        if goal is None:
            if "goal" in record or "stop_reason" in record:
                raise ValueError("Cannot drop a committed federation goal")
            return None
        from ..federated import validate_goal

        return validate_goal(goal, record, step=row["step"], budget=budget)

    intent = dest / "pending-update.json"
    stopped = stop_reason(previous)
    previous, needs_commit = recover_pending(dest, previous, through_step=end)
    if needs_commit:
        if stopped:
            raise ValueError("Pending update follows an already completed federation goal")
        stopped = stop_reason(previous)
    if stopped:
        # Finish an interrupted terminal FULL, even off the normal preview grid.
        end = previous["step"]
        milestones.add(end)
    observations = dest / ("previews" if preview is not None else phase)

    def finish(result, *, cached=False):
        if goal is None:
            return result
        if not stop_reason(previous) or previous["step"] != end or result["raw"] != previous["raw"]:
            raise ValueError("Final observation differs from the committed federation goal")
        if cached:
            federation.publish_completed(previous["federated"])
        return dict(result, step=end, federated=previous["federated"])

    def preview_pending(result):
        # Legacy receipts saved both a render failure and an empty panel as [].
        if "preview_status" in result:
            return result["preview_status"] != "complete"
        pairs = result.get("pairs", [])
        return not pairs or any(p.get("reason") == "Quick strength search could not be measured." for p in pairs)

    def observe(step, raw, inference=None):
        result_path = observations / f"{step}.json"
        intermediate = step < end
        result = read(result_path) if result_path.exists() else None
        if result is not None:
            if result["raw"] != asdict(raw) or file_pin(raw.path) != raw:
                raise ValueError("Saved observation differs from RAW")
        if preview is not None:
            if result is None or preview_pending(result):
                result = dict(raw=asdict(raw), step=step, pairs=(result or {}).get("pairs", []))
                try:
                    result["pairs"] = preview(raw, variation, inference)
                    pending = any(p.get("selection_status") == "unmeasured" for p in result["pairs"])
                    result["preview_status"] = "unmeasured" if pending else "complete"
                except (OSError, RuntimeError) as error:
                    result.update(preview_status="unavailable", error_type=type(error).__name__)
                    print(f"Checkpoint preview unavailable at update {step}: {type(error).__name__}", flush=True)
                atomic_json(result_path, result)
            return result
        if result is None or panel_needs_reading(result) or result.get("integrity_only") and not intermediate:
            cases = panels["rates" if phase == "screen" else "steps"]
            measured = outputs.compare(
                cases, variation, raw, 1.0, "constant", owner=inference, integrity_only=intermediate
            )
            save_panel(result_path, result, measured)
            result = measured
            print(
                json.dumps(
                    dict(
                        phase=phase,
                        update=step,
                        budget=end,
                        rates=rates,
                        mean_gain=result["mean_gain"],
                        integrity=result["status"],
                    )
                ),
                flush=True,
            )
        if result["status"] == "fail":
            atomic_json(
                dest / "failure.json", dict(step=step, phase=phase, result=result)
            )
            raise Catastrophe(f"Catastrophic output at update {step}")
        if (
            phase == "fit"
            and step < end
            and (
                always_check_rates
                or (cut < step and (dest / "screen" / f"{cut}.json").is_file())
            )
        ):
            # A screened scene can break earlier than the separate step panel.
            # Check while the current weights are still installed, before the next update.
            score_rate_panel(
                dest,
                dest / "fit-screen" / f"{step}.json",
                step,
                raw,
                lambda: outputs.compare(
                    panels["rates"], variation, raw, 1.0, "constant", owner=inference, integrity_only=True
                ),
            )
        return result

    def observe_saved(step, raw):
        inference = open_inference(
            rt,
            variation,
            raw=raw,
            owner_admission=lambda req: (
                req["RAW"] == asdict(raw) and req["model_identity"] == rt.identity
            ),
        )
        try:
            return observe(step, raw, inference)
        finally:
            inference.close()

    if previous and preview is not None:
        # Retry incomplete historical observations from their own RAW. The live
        # training owner, if opened later, will be at a different step.
        saved_steps = {int(p.stem) for p in observations.glob("*.json") if p.stem.isdecimal()}
        for step in sorted(milestones | saved_steps):
            if step >= end or step > previous["step"] or step == previous["step"] and step in milestones:
                continue
            path = observations / f"{step}.json"
            result = read(path) if path.is_file() else {}
            if not preview_pending(result):
                continue
            update = dest / "updates" / f"{step:06d}.json"
            if update.is_file() and "raw" in (row := read(update)):
                observe_saved(step, Checkpoint(**row["raw"]))
    if previous and not needs_commit and previous["step"] >= end:
        last_result = observations / f"{end}.json"
        # Completed requests use the retained RAW. A resumed or borrowed cursor
        # can itself be the only update record for this exact step.
        update = dest / "updates" / f"{end:06d}.json"
        records = [previous] if previous["step"] == end else []
        if update.is_file():
            records.append(read(update))
        if any(row["step"] != end for row in records):
            raise ValueError(f"Update record differs from the requested step {end}")
        if goal is not None and (len(records) != 2 or records[0] != records[1]):
            raise ValueError("Terminal federation cursor differs from the update receipt")
        raws = [row["raw"] for row in records if "raw" in row]
        if last_result.exists():
            result = read(last_result)
            if file_pin(result["raw"]["path"]) != Checkpoint(**result["raw"]):
                raise ValueError(f"Retained RAW differs at {last_result}")
            if result.get("step", end) != end or any(raw["sha256"] != result["raw"]["sha256"] for raw in raws):
                raise ValueError(f"Observation differs from the committed update at {last_result}")
            if preview is not None:
                if not preview_pending(result):
                    return finish(result, cached=True)
            elif not result.get("integrity_only") and not panel_needs_reading(result):
                return finish(result, cached=True)
        if raws:
            if any(raw != raws[0] for raw in raws):
                raise ValueError(f"Committed RAW records differ at update {end}")
            return finish(observe_saved(end, Checkpoint(**raws[0])), cached=True)
        if previous["step"] > end:
            raise Unmeasured(f"No retained RAW at historical update {end}")
        # Exactly at the requested step with only a FULL: restore it once to
        # materialize the newly requested milestone RAW, without an update.
    if previous and ("federated" in previous) != (federation is not None):
        raise ValueError("Cannot switch federation on or off within a committed fit")
    directory = dest / "attempts" / uuid4().hex
    comparison = dict(architecture=architecture) if architecture else {}
    if architecture in (JOINT, JOINT2):
        comparison["sigma"] = JOINT_SIGMA
    elif architecture == V2:
        receipt = os.environ.get("ANIMA_PAIRED_RECIPE") if explicit_comparison else None
        if receipt:
            comparison.update(paired_options(read(Path(receipt))))
        else:
            # Keep the original cohort identity when opening the absolute width-128 profile.
            incumbent = paired_options()
            comparison.update(paired_spectral_norm=incumbent["paired_spectral_norm"], sigma=incumbent["sigma"])
    owner = open_training(
        rt,
        cache,
        directory,
        variation,
        mode="resume" if previous else "fork" if parent else "fresh",
        cohort_id="anima-study-"
        + digest(dict(rates=rates, cache=cache.index["fingerprint"],
                      particlegan=PG_VERSION, preset='unified_v20',
                      **comparison,
                      **(dict(parent=parent.sha256) if parent else {}),
                      **(dict(seed=seed) if seed != 1 else {}),
                      **(dict(critic=parent_full.sha256) if parent_full else {}))),
        **comparison,
        resume=Checkpoint(**previous["full"]) if previous else None,
        fork=None if previous else parent,
        **(dict(critic_from=parent_full) if parent_full and not previous else {}),
        preset='unified_v20',
        seed=seed,
        batch_size=2,
        total_steps=max(schedule_horizon or budget, budget),
        critic_width=32,
        ema_decay=None,
        lr=rates["g"],
        d_lr_mult=rates["d"] / rates["g"],
        prior_lr_mult=rates["particle"] / rates["g"],
        native_admission=lambda req: check_native_cache(rt, cache, req),
    )
    with ExitStack() as resources:
        resources.callback(owner.close)
        if (
            owner.game.recipe.effective_critic_formulation != 'unified_v20'
            or owner.game.recipe.optimizer_family != "unified_v20_equil"
            or owner.game.recipe.prior_regularizer != 'unified_v20'
            or owner.game.recipe.ema_decay != 0.0
        ):
            raise ValueError("Unexpected stock ParticleGAN recipe")
        actual = resolve_rates(owner.game, rates)
        if previous is not None and owner.step != previous["step"]:
            raise ValueError("Restored cursor differs from committed FULL")
        master = None
        if federation is not None:
            restored = previous["federated"] if previous else None
            master = resources.enter_context(federation.master(owner, cache, budget, restored))
        if previous is None:
            previous = dict(
                step=0,
                full=asdict(owner.entry_FULL),
                raw=asdict(owner.entry_RAW),
                rates=actual,
            )
            if master is not None:
                previous["federated"] = master.checkpoint([])
            atomic_json(cursor, previous)
        new_milestone = owner.step in milestones and "raw" not in previous
        if new_milestone:
            previous["raw"] = asdict(owner.entry_RAW)
        if needs_commit or new_milestone:
            atomic_json(dest / "updates" / f"{owner.step:06d}.json", previous)
            atomic_json(cursor, previous)
            if needs_commit:
                intent.unlink()
        if owner.step in milestones:
            observe(owner.step, Checkpoint(**previous["raw"]))
        while owner.step < end:
            step = owner.step + 1
            pending = dict(step=step, base=previous["full"], output=str(directory / f"FULL{step:06d}.pt"))
            atomic_json(intent, pending)
            start_ms = int(time.monotonic() * 1000)
            metrics = owner.update()
            end_ms = int(time.monotonic() * 1000)
            if metrics["step"] != previous["step"] + 1 or owner.step != metrics["step"]:
                raise ValueError("Native optimizer update count differs")
            if master is not None:
                pending["federated"] = master.advance(owner.step, start_ms, end_ms)
                atomic_json(intent, pending)
                if pending["federated"].get("stop_reason"):
                    end = owner.step
                    milestones.add(end)
            current = dict(
                step=owner.step,
                full=asdict(owner.save()),
                rates=actual,
                metrics=metrics,
            )
            if master is not None:
                current["federated"] = pending["federated"]
            if owner.step in milestones:
                raw = owner.export(directory / f"RAW{owner.step:06d}.safetensors")
                current["raw"] = asdict(raw)
            atomic_json(dest / "updates" / f"{owner.step:06d}.json", current)
            atomic_json(cursor, current)
            intent.unlink()
            if master is not None:
                master.publish()
            # A committed FULL with an observed RAW is durable. Keep ordinary
            # recovery storage bounded by retiring the preceding transient FULL.
            old = Path(previous["full"]["path"])
            if "raw" not in previous and old.is_relative_to(dest / "attempts"):
                old.unlink(missing_ok=True)
            previous = current
            if owner.step in milestones:
                observe(owner.step, raw)
    return finish(read(observations / f"{end}.json"))


def rate_candidates(reference):
    yield reference
    for role in ("g", "d", "particle"):
        for factor in (0.5, 2.0):
            yield reference | {role: reference[role] * factor}


def score_rate_panel(arm, receipt, step, raw, measure):
    result = read(receipt) if receipt.is_file() else None
    if result is not None and (result["raw"] != asdict(raw) or file_pin(raw.path) != raw):
        raise ValueError("Screening scene check differs from its saved RAW")
    if result is None or panel_needs_reading(result):
        measured = measure()
        save_panel(receipt, result, measured)
        result = measured
    if result["status"] == "fail":
        atomic_json(
            arm / "failure.json", dict(step=step, phase="fit-rate-panel", result=result)
        )
        raise Catastrophe(
            f"A screened case developed a catastrophic defect at update {step}"
        )
    return result


def recheck_screened_cases(
    outputs, cache, panels, rates, horizon, fit, *, required=False
):
    """Check the original screening scenes at the full training budget."""
    arm = arm_path(outputs.root, rates)
    if not required and not (arm / "screen" / f"{screen_step(horizon)}.json").is_file():
        return
    raw = Checkpoint(**fit["raw"])

    def measure():
        rt = outputs.runtime
        variation = cache.index["identity"]["variation"]
        owner = open_inference(
            rt,
            variation,
            raw=raw,
            owner_admission=lambda request: (
                request["model_identity"] == rt.identity
                and request["RAW"] == asdict(raw)
            ),
        )
        try:
            return outputs.compare(
                panels["rates"], variation, raw, 1.0, "constant", owner=owner
            )
        finally:
            owner.close()

    result = score_rate_panel(arm, arm / "fit-rate-panel.json", horizon, raw, measure)
    if result["status"] != "pass":
        raise Unmeasured(
            "Full-budget integrity on the original rate panel was unmeasured"
        )

    return result


def select_checkpoint(root, rates, horizon, *, outputs=None):
    """Use the final budgeted RAW for calibration once its integrity is measured."""
    arm = arm_path(root, rates)
    check_failed_arm(arm)
    path = arm / "fit" / f"{horizon}.json"
    if not path.is_file():
        raise Unmeasured(f"Missing final checkpoint at update {horizon}")
    final = read(path)
    screened = arm / "fit-rate-panel.json"
    if screened.exists():
        panel = read(screened)
        if panel["raw"] != final["raw"]:
            raise ValueError("Final screening panel belongs to a different checkpoint")
        if panel["status"] != "pass":
            raise Unmeasured(f"Final checkpoint at update {horizon} failed the original rate panel")
    if final["status"] != "pass":
        raise Unmeasured(f"Final checkpoint at update {horizon} lacks measured intact outputs")
    if outputs is not None:
        final = outputs.with_objective(final)
    if selection_score(final) is None:
        raise Unmeasured("Final checkpoint lacks a complete selection objective")
    return final


def select_strength(results, receipt, recheck=None):
    """Rank by effect, excluding settings that regress on earlier screening cases."""
    eligible = sorted(
        (r for r in results if r["status"] == "pass"), key=lambda r: -r["mean_gain"]
    )
    for candidate in eligible:
        if recheck is not None:
            evidence = recheck(candidate)
            candidate["rate_panel"] = evidence
            candidate["status"] = evidence["status"]
            atomic_json(receipt, results)
        if candidate["status"] == "pass":
            return candidate
    raise Unmeasured("No measured usable strength")


def refine_strength(raw, cases, evaluate, strongest, *, anchor=None):
    """Refine both sides of an intact leader and expand a rising upper edge."""
    from particle_sliders.alpha_search import AlphaObservation, search_alpha
    from particle_sliders.candidate_failure import FileRecord

    ids = tuple(digest([case["prompt"], case["seed"]]) for case in cases)
    grid = [0.5, 0.75, 1.0, 1.25, 1.5]
    if anchor is not None:
        grid = sorted(set(grid + [anchor]))

    def observe(alpha):
        row = evaluate(alpha)
        return {
            digest([pair["case"]["prompt"], pair["case"]["seed"]]): AlphaObservation(
                pair["case"]["off"]["judgment"]["score"],
                pair["on"]["judgment"]["score"],
                row["status"],
            )
            for pair in row["pairs"]
        }

    # A measured plateau needs no extension. An unmeasured upper edge is a
    # bracket boundary; its interval can still contain an intact, stronger edit.
    while grid[0] > 0.03125:
        first = evaluate(grid[0])
        others = [
            row["mean_gain"]
            for alpha in grid[1:]
            if (row := evaluate(alpha))["status"] == "pass"
        ]
        if others and (first["status"] != "pass" or first["mean_gain"] <= max(others)):
            break
        grid.insert(0, grid[0] / 2)

    while grid[-1] < strongest:
        edge = evaluate(grid[-1])
        lower = [
            row["mean_gain"]
            for alpha in grid[:-1]
            if (row := evaluate(alpha))["status"] == "pass"
        ]
        if edge["status"] != "pass" or (lower and edge["mean_gain"] <= max(lower)):
            break
        grid.append(min(strongest, grid[-1] * 1.5))
    search_alpha(
        checkpoint=FileRecord(**asdict(raw)),
        case_ids=ids,
        alphas=grid,
        evaluate=observe,
        refinement_rounds=2,
    )


def tune(outputs, cache, panels, selected, *, screened=False, receipt=None):
    """Calibrate one constant alpha on a single frozen RAW and fixed selection cases."""
    rt = outputs.runtime
    raw = Checkpoint(**selected["raw"])
    variation = cache.index["identity"]["variation"]
    owner = open_inference(
        rt, variation, raw=raw,
        owner_admission=lambda request: (
            request["model_identity"] == rt.identity and request["RAW"] == asdict(raw)
        ),
    )
    try:
        return calibrate_constant(outputs, panels, variation, raw, screened=screened, owner=owner, receipt=receipt)
    finally:
        owner.close()


def calibration_score(row, objective):
    if row["status"] != "pass":
        return None
    return selection_score(row, objective)


def calibrate_constant(outputs, panels, variation, raw, *, screened=False, owner=None, receipt=None):
    """Select one constant strength for an already loaded, verified RAW."""
    receipt = receipt or outputs.root / "strengths.json"
    if receipt.exists() and any(r["profile"] != "constant" for r in read(receipt)):
        archived = receipt.with_name(receipt.stem + "-before-constant.json")
        if not archived.exists():
            atomic_json(archived, read(receipt))
    measured = {}
    objective = getattr(outputs, "objective", MATCHED_GAIN)
    steps = sampling(getattr(outputs, "runtime", None)).steps

    def evaluate(alpha):
        if alpha not in measured:
            row = outputs.compare(panels["steps"], variation, raw, alpha, "constant", owner=owner)
            if (row["raw"] != asdict(raw) or row["profile"] != "constant"
                    or row["alpha"] != alpha or row["gains"] != [alpha] * steps):
                raise ValueError("Alpha selection requires the pinned RAW and one identical gain per sampling step")
            if screened and row["status"] == "pass":
                panel = outputs.compare(panels["rates"], variation, raw, alpha, "constant", owner=owner)
                row = dict(row, selection_status=row["status"], rate_panel=panel, status=panel["status"])
            measured[alpha] = row
            atomic_json(receipt, list(measured.values()))
        return measured[alpha]

    if {c["prompt"] for c in panels["steps"]} & {c["prompt"] for c in panels.get("confirm", [])}:
        raise ValueError("Alpha search and confirmation prompts overlap")
    trials = search_constant(lambda a: calibration_score(evaluate(a), objective))
    available = [a for a in trials if trials[a] is not None]
    if not available or max(trials[a] for a in available) <= 0:
        raise Unmeasured(f"No intact alpha with a positive measured {objective}")
    alpha = max(available, key=lambda a: (trials[a], -a))
    verify_search(list(trials.items()), alpha)
    selected = measured[alpha]
    reservation = dict(objective=objective, protocol=bound_protocol(objective),
                       raw_sha256=raw.sha256, cases_sha256=digest(panels["steps"]),
                       trials=[[a, value] for a, value in trials.items()], alpha=alpha)
    reservation["admission"] = "intact-v1"
    bound = receipt.with_name(receipt.stem + "-reservation.json")
    if bound.exists() and read(bound) != reservation:
        old = read(bound)
        same_inputs = all(old.get(key) == reservation[key] for key in ("objective", "protocol", "raw_sha256", "cases_sha256"))
        if ("admission" in old or not same_inputs or (outputs.root / "confirmation-selection.json").exists()
                or (outputs.root / "outcome.json").exists()):
            raise ValueError("Scalar search differs from its reserved objective, RAW or case panel")
        atomic_json(bound.with_name(bound.stem + "-before-integrity.json"), old)
    atomic_json(bound, reservation)
    return selected


def validate_calibration(root, strength, cases, outputs):
    """Refuse a held-out render when its scalar was selected with another metric or RAW."""
    objective = outputs.objective
    steps = sampling(getattr(outputs, "runtime", None)).steps
    proof = read(root / "strengths-reservation.json")
    policy = dict(objective=objective, protocol=bound_protocol(objective),
                  raw_sha256=strength["raw"]["sha256"], cases_sha256=digest(cases))
    if any(proof.get(key) != value for key, value in policy.items()):
        raise ValueError("Reserved alpha does not belong to this study objective, RAW and panel")
    if proof.get("admission") not in (None, "intact-v1"):
        raise ValueError("Unknown scalar admission policy")
    historical = "admission" not in proof and (root / "outcome.json").is_file()
    record = []
    for trial in read(root / "strengths.json"):
        alpha = trial["alpha"]
        if (trial["raw"] != strength["raw"] or trial["profile"] != "constant"
                or trial["gains"] != [alpha] * steps or [p["case"] for p in trial["pairs"]] != cases):
            raise ValueError("Scalar search contains different weights, intervals or cases")
        value = selection_score(trial, objective) if historical else calibration_score(trial, objective)
        if objective in BOUND and selection_score(outputs.with_objective(trial), objective) != selection_score(trial, objective):
            raise ValueError("Stored trial score differs from its bound design observations")
        record.append([alpha, value])
    if record != proof["trials"] or proof["alpha"] != strength["alpha"]:
        raise ValueError("Held-out selection differs from the scalar search reservation")
    verify_search(record, strength["alpha"])
    if (strength["profile"] != "constant" or strength["gains"] != [strength["alpha"]] * steps
            or dict(record)[strength["alpha"]] != selection_score(strength, objective)):
        raise ValueError("Reserved strength or objective differs from the winning search trial")


def measure_strength(outputs, cache, cases, strength):
    rt = outputs.runtime
    variation = cache.index["identity"]["variation"]
    raw = Checkpoint(**strength["raw"])
    owner = open_inference(
        rt,
        variation,
        raw=raw,
        owner_admission=lambda request: (
            request["model_identity"] == rt.identity and request["RAW"] == asdict(raw)
        ),
    )
    try:
        return outputs.compare(
            cases,
            variation,
            raw,
            strength["alpha"],
            strength["profile"],
            owner=owner,
        )
    finally:
        owner.close()


def confirm(outputs, cache, panels, strength):
    value = calibration_score(strength, outputs.objective)
    if value is None or not value > 0:
        raise Unmeasured("Cannot confirm a strength without an intact positive calibration")
    return measure_strength(outputs, cache, panels["confirm"], strength)

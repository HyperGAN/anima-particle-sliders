"""Report the pinned slider effect on exactly matched confirmation cases."""

from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from particle_sliders.alpha_tune_jev import JEV_MODEL
from particle_sliders.candidate_failure import FileRecord

from ..contracts import digest
from .outputs import read
from .objectives import BOUND, DISTINCT_BOSS, WORKING_BOSS, protocol_id, selection_score


CONFIGS = Path(__file__).resolve().parents[2] / "configs/anima"
REFERENCES = {
    "final boss": CONFIGS / "final-boss-reference.json",
    "1990s anime": CONFIGS / "1990s-anime-reference.json",
    "visually appealing character": CONFIGS / "character-appeal-reference.json",
}


def compare_reference(concept, confirmation, rubric, *, measure_reference=None):
    reference = read(REFERENCES[concept.casefold()])
    report = dict(
        reference=reference["name"],
        raw_sha256=reference["raw_sha256"],
        role="study_candidate",
        status="unmatched",
        decision="reference_unmeasured",
    )
    if reference["judge"] != JEV_MODEL or reference["rubric_sha256"] != digest(rubric):
        return report
    expected = {
        (r["prompt_sha256"], r["seed"], r["off_sha256"]): r for r in reference["cases"]
    }
    objective = confirmation.get("objective")
    design = objective in BOUND
    rows = []
    for pair in confirmation["pairs"]:
        case = pair["case"]
        key = (digest(case["prompt"]), case["seed"], case["off"]["output"]["sha256"])
        matched = expected.pop(key, None)
        if (
            matched is None
            or (not design and (pair["gain"] is None or matched["off_score"] != case["off"]["judgment"]["score"]))
        ):
            return report
        rows.append(
            dict(
                seed=case["seed"],
                off_sha256=key[2],
                reference_gain=matched["on_score"] - matched["off_score"],
                reference_integrity=matched["integrity"],
                reference_on_sha256=matched["on_sha256"],
                trial_gain=pair["gain"],
                trial_integrity=pair["on"]["integrity"]["status"],
                trial_on_sha256=pair["on"]["output"]["sha256"],
            )
        )
    if expected:
        return report
    baseline = fmean(r["reference_gain"] for r in rows)
    gains = [r["trial_gain"] for r in rows]
    trial = fmean(gains) if None not in gains else None
    trial_value, reference_value = trial, baseline
    if design:
        # A reference is comparable only where it was measured with the same registered objective.
        pinned = reference.get("distinct_boss" if objective == DISTINCT_BOSS else objective, {})
        protocol = protocol_id(objective)
        trial_value = selection_score(confirmation)
        if confirmation.get("design_protocol") != protocol or trial_value is None:
            return report
        if not pinned and objective == WORKING_BOSS and measure_reference and confirmation["status"] == "pass":
            # The published reference predates the working Boss judge. Reuse its exact ON
            # pixels with the matched OFFs and the same protocol used for the candidate.
            pairs = []
            for pair, row in zip(confirmation["pairs"], rows, strict=True):
                sha = row["reference_on_sha256"]
                image = FileRecord.from_path(CONFIGS / "final-boss-reference" / f"{sha}.png")
                if image.sha256 != sha:
                    raise ValueError("Bundled Final Boss reference image differs from its pin")
                pairs.append(dict(case=pair["case"], on=dict(output=asdict(image))))
            measured = measure_reference(dict(raw={"sha256": reference["raw_sha256"]},
                                              gains=reference["gains"], pairs=pairs))
            pinned = dict(protocol=measured["design_protocol"], score=selection_score(measured, objective))
            report["reference_observation"] = measured["design_observation"]
        if pinned.get("protocol") != protocol or pinned.get("score") is None:
            return report
        reference_value = pinned["score"]
        report.update(objective=objective, reference_score=reference_value, trial_score=trial_value)
    decision = "retain_reference"
    if confirmation.get("status") == "pass" and trial_value > reference_value:
        decision = "exceeds_reference"
    return dict(
        report,
        status="matched",
        decision=decision,
        cases=rows,
        reference_mean_gain=baseline,
        trial_mean_gain=trial,
        difference=trial_value - reference_value,
    )


def compare_boss_reference(confirmation, rubric):
    """Replay comparisons recorded by the original Final Boss study scripts."""
    return compare_reference("Final Boss", confirmation, rubric)

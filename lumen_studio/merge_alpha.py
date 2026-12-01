"""Calibrate the strength of a fitted Anima merge on finished images."""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from particle_sliders.alpha_search import AlphaObservation, search_alpha
from particle_sliders.alpha_tune_jev import JevJudge, _Image
from particle_sliders.candidate_failure import FileRecord

from .model_profiles import sampling
from .vibe_integrity import FrameIntegrity

BASE_ALPHAS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
PROTOCOL = "anima-merge-finished-effect-v1"
QUESTIONS = {"effect": {
    "type": "score",
    "instructions": (
        "Use image_1 (sliders off) and image_2 (the original slider rack on) to identify "
        "the visible changes the rack introduces. Score how strongly image_3 expresses "
        "that same combination of effects. Reward the visible shared effects. Ignore "
        "unrelated changes, pixel similarity, and general appeal. Give no credit for "
        "a stronger unrelated change or a change in the opposite direction."
    ),
    "criteria": ["No matching effect", "Faint or partial matching effect", "Clear matching effects",
                 "Most matching effects are strong", "The combined matching effects are unmistakable"],
}}


def search_merge_alpha(runtime, checkpoint, strengths, set_alpha, prompt, seed, width, height,
                       progress):
    result = {"protocol": PROTOCOL, "status": "unmeasured", "selected_alpha": None,
              "applied_alpha": 1.0, "trials": []}
    if not os.environ.get("NANOGPT_API_KEY", "").strip():
        return dict(result, reason="No vision judge configured")

    directory = checkpoint.parent
    judge = JevJudge(directory / "judgments", "combined source rack effect")
    integrity = FrameIntegrity(directory / "judgments", scene=True)
    steps = sampling(runtime).steps
    cases = (seed ^ 4, seed ^ 5)
    frozen = FileRecord.from_path(checkpoint)
    result.update(case_seeds=cases, frozen_sha256=frozen.sha256, sampler_steps=steps)

    def render(case, name, mix):
        path = directory / f"{case}-{name}.png"
        with runtime.mixer.scales(mix):
            runtime.render(prompt, case, width=width, height=height, steps=steps).save(path)
        return FileRecord.from_path(path)

    def observe(references, on):
        status = integrity.check(on)["status"]
        if status != "pass":
            return AlphaObservation(0.0, None, status)
        values = judge._decide(tuple(map(_Image.read, (*references, on))),
                               "Compare the finished images for the visible effects of the source rack.",
                               QUESTIONS)
        # The reference marks the visible change from OFF, whose change from itself is zero.
        return AlphaObservation(0.0, values["effect"] if values is not None else None, status)

    progress(227, "Rendering matched references for the merge alpha search")
    references = {str(case): (render(case, "off", {}), render(case, "rack", strengths))
                  for case in cases}
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        checks = pool.map(integrity.check, (image for pair in references.values() for image in pair))
        if any(check["status"] != "pass" for check in list(checks)):
            return dict(result, reason="The starting image or original rack could not be qualified")
        trial = 0
        storage_rejected = []

        def evaluate(alpha):
            nonlocal trial
            trial += 1
            progress(227 + trial, f"Testing merge alpha {alpha:g} on finished images")
            try:
                mix = set_alpha(alpha)
            except OverflowError:
                storage_rejected.append(alpha)
                return {}
            pending = {
                case: pool.submit(observe, pair, render(case, f"alpha-{alpha:g}", mix))
                for case, pair in references.items()
            }
            return {case: reading.result() for case, reading in pending.items()}

        search = search_alpha(checkpoint=frozen, case_ids=references, alphas=BASE_ALPHAS,
                              evaluate=evaluate)
    result["trials"] = [asdict(trial) for trial in search.trials]
    if storage_rejected:
        result["storage_rejected"] = storage_rejected
    if not search.best:
        if all(trial.status == "fail" for trial in search.trials):
            result["status"] = "fail"
        return dict(result, reason="No tested alpha had complete scores and intact outputs")
    alpha = min(search.best, key=lambda trial: (abs(trial.alpha - 1.0), trial.alpha)).alpha
    return dict(result, status="pass", selected_alpha=alpha, applied_alpha=alpha)

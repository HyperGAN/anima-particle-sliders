"""Measure held-out effect at fixed dial settings after Studio has selected the RAW and strength."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

from particle_sliders.alpha_tune_jev import _Image
from particle_sliders.candidate_failure import FileRecord

from lumen_studio.contracts import atomic_json, file_hash
from lumen_studio.study.judge import StudyJudge, provider_identity
from lumen_studio.study.objectives import MATCHED_GAIN
from lumen_studio.study.outputs import Outputs, read

from campaign import open_runtime
from regime import loaded


def measure(root, provider):
    result = read(root / "result.json")
    binding = read(root / "comparison.json")
    source = Path(binding["inputs"])
    spec = read(source / "spec.json")
    frozen = read(source / "comparison-panels.json")
    cases = {scene["id"]: frozen[scene["id"]] for group in ("ranking", "confirmation") for scene in spec[group]}
    identity = read(root / "decision-provider.json")
    if identity != provider_identity(provider) or any(file_hash(c["off"]["path"]) != c["off"]["sha256"] for c in cases.values()):
        raise ValueError("Held-out OFF images or their rating provider changed")
    question = read(root / "scene-questions.json")["effect"]
    rt = open_runtime(checkpointing=False)
    try:
        out = Outputs(root, rt, result["vibe"], question["questions"]["effect"], objective=MATCHED_GAIN)
        judge = StudyJudge(root / "readings", result["vibe"], provider)
        def rate(item):
            scene, ref = item
            image = _Image.read(FileRecord(**ref))
            rating = judge._decide((image,), question["state"], question["questions"])
            return scene, dict(off=cases[scene]["baseline"]["effect"], on=rating["effect"] if rating else None,
                               off_sha256=cases[scene]["off"]["sha256"], on_sha256=ref["sha256"])
        raw = result["raw"]
        doses = {"half_unit": .5, "unit": 1., "half_selected": result["alpha"] / 2, "selected": result["alpha"]}
        measurements = {}
        with loaded(rt, out, result["updates"], raw) as render, ThreadPoolExecutor(12) as pool:
            for alpha in dict.fromkeys(doses.values()):
                rows = dict(pool.map(rate, render(cases, alpha).items()))
                valid = all(row["on"] is not None and row["off"] is not None for row in rows.values())
                gain = 100 * fmean(row["on"] - row["off"] for row in rows.values()) if valid else None
                measurements[alpha] = dict(alpha=alpha, rows=rows, effect_gain_points=gain)
        atomic_json(root / "effect-transition.json", dict(
            protocol="heldout-effect-doses-v1", inputs_sha256=binding["inputs_sha256"],
            raw_sha256=raw["sha256"], provider=identity,
            doses={name: measurements[alpha] for name, alpha in doses.items()}))
    finally:
        rt.close()

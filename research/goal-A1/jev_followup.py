"""Run the four archived Boss OFF questions or the registered native anime follow-up."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import sys
from unittest.mock import patch

PRODUCT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PRODUCT))
from jev_tranche import JevTranche, index, init, report
from particle_sliders import alpha_tune_jev
from particle_sliders.candidate_failure import FileRecord
from lumen_studio.study import cli, training, working_score
from lumen_studio.study.judge import StudyJudge
from lumen_studio.study.outputs import Outputs
from lumen_studio.contracts import atomic_json, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("index", "boss-off", "boss-admission", "anime", "summary")
    )
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--archive", type=Path, action="append", default=[])
    parser.add_argument("--panels", type=Path)
    parser.add_argument("--entry-receipt", type=Path)
    parser.add_argument("--seed", type=int, choices=(1, 2, 3), default=1)
    args, rest = parser.parse_known_args()
    root = args.state.resolve()
    init(root)
    if args.action == "index":
        index(root, args.archive)
        return 0
    if args.action == "summary":
        print(json.dumps(report(root), default=str))
        return 0

    unit = args.action if args.action.startswith("boss") else f"anime-{args.seed}"
    budget = JevTranche(root, unit)
    if args.action == "boss-off":
        cases = json.loads(args.panels.read_bytes())["cases"]
        old = json.loads(args.entry_receipt.read_bytes())["metrics"]["concepts"][
            "Final Boss"
        ]
        missing = set(old["coverage"]["jev"]["missing"])
        spec = json.loads((PRODUCT / "configs/anima/adult-study.json").read_bytes())
        rubric = spec["concepts"]["Final Boss"]["effect"]
        results = []
        for row in cases:
            image = alpha_tune_jev._Image.read(FileRecord(**row["off"]))
            questions = {"effect": rubric}
            binding = dict(
                endpoint=alpha_tune_jev.JEV_URL,
                model=alpha_tune_jev.JEV_MODEL,
                state=Outputs.score_state,
                questions=questions,
                images=[image.identity()],
            )
            key = alpha_tune_jev._digest(binding)
            if key not in missing:
                continue
            answer = budget.decide((image,), Outputs.score_state, questions)
            results.append(
                dict(
                    case=row["id"],
                    render_seed=row["request"]["seed"],
                    off_sha256=image.record.sha256,
                    request_sha256=key,
                    effect=answer["effect"] if answer is not None else None,
                )
            )
        assert len(results) == len(missing) == 4
        atomic_json(root / "boss-off-outcome.json", results)
        print(json.dumps(results))
        return 0

    options = cli.arguments(rest)
    boss = args.action == "boss-admission"
    concept = "Final Boss" if boss else "1990s anime"
    slug = "boss" if boss else "anime"
    if options.vibe.casefold() != concept.casefold() or options.search_rates:
        raise ValueError("Use the fixed recipe for the selected concept")
    if boss and (
        not options.prepare_only or options.boss_targets is None or args.seed != 1
    ):
        raise ValueError(
            "Boss admission is limited to preparation of the seed-independent late-cues inputs"
        )
    panels = json.loads(
        (PRODUCT / "research/goal-A1/panels" / f"{slug}-development.json").read_bytes()
    )
    registered_rates = (0.00075, 0.009, 0.03) if boss else (0.000375, 0.018, 0.03)
    rates = (options.g_lr, options.d_lr, options.particle_lr)
    if rates != registered_rates or options.steps != 192:
        raise ValueError("Expected the registered rates and 192-update budget")
    run_root = options.out.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    pin = run_root / "a1-jev-arm.json"
    binding = dict(
        concept=options.vibe,
        seed=args.seed,
        panels=digest(panels),
        steps=options.steps,
        rates=list(rates),
    )
    if pin.exists() and json.loads(pin.read_bytes()) != binding:
        raise ValueError("Seed or recipe differs from the bound research arm")
    if not pin.exists():
        if (run_root / "rates").exists() or (run_root / "outcome.json").exists():
            raise ValueError("Use a fresh output directory for this arm")
        atomic_json(pin, binding)
    stock_panels = cli.study_panels

    def groups(spec, concept, path):
        stock, watch = stock_panels(spec, concept, path)
        return stock | {"steps": panels["steps"], "confirm": panels["confirm"]}, watch

    def decide(_, images, state, questions):
        return budget.decide(images, state, questions)

    def mercury_denied(*_args, **_kwargs):
        raise RuntimeError("No charged Mercury requests in the A1 Jev tranche")

    with ExitStack() as stack:
        stack.enter_context(patch.object(cli, "study_panels", groups))
        stack.enter_context(
            patch.object(cli, "train", partial(training.train, seed=args.seed))
        )
        stack.enter_context(patch.object(StudyJudge, "_decide", decide))
        stack.enter_context(patch.object(alpha_tune_jev.JevJudge, "_decide", decide))
        stack.enter_context(patch.object(working_score, "urlopen", mercury_denied))
        return cli.main(rest)


if __name__ == "__main__":
    sys.exit(main())

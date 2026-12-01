"""Run Anima's stock study with a bound training seed, frozen teachers and cached judgments."""

import argparse
from contextlib import ExitStack
from functools import partial
import fcntl
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PRODUCT = HERE.parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--seed", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--panel", choices=("development", "held-out"), default="development")
    parser.add_argument("--jev-cache", type=Path, action="append", default=[])
    parser.add_argument("--mercury-cache", type=Path, action="append", default=[])
    options, rest = parser.parse_known_args(argv)
    from lumen_studio.contracts import atomic_json, digest
    from lumen_studio.study import cli, training, working_score
    from lumen_studio.study.judge import StudyJudge
    from particle_sliders import alpha_tune_jev
    from retained import RetainedReaders

    args = cli.arguments(rest)
    slug = {"final boss":"boss", "1990s anime":"anime"}[args.vibe.casefold()]
    panels = json.loads((HERE / "panels" / f"{slug}-development.json").read_bytes())
    if options.panel == "held-out":
        panels["confirm"] = json.loads((HERE / "panels" / f"{slug}-held-out.json").read_bytes())
    root = args.out.resolve()
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise ValueError("Stage a qualified product manifest and frozen teachers before fitting")
    config = dict(seed=options.seed, panel=options.panel, panels=digest(panels),
                  manifest=digest(json.loads(manifest.read_bytes())), concept=args.vibe.casefold())
    with (root / ".a1.lock").open("a") as lock, ExitStack() as patches:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = root / "a1-seed.json"
        if binding.exists():
            if json.loads(binding.read_bytes()) != config:
                raise ValueError("Refusing to resume a different seed, panel or teacher manifest")
        else:
            if any((root / p).exists() for p in ("rates", "training-selection.json", "outcome.json", "data-config.json", "validation.json")):
                raise ValueError("Start with a fresh research arm and copy only frozen inputs")
            atomic_json(binding, config)

        def groups(stock_spec, concept, run_root):
            base, watch_rates = original_panels(stock_spec, concept, run_root)
            return base | {"steps": panels["steps"], "confirm": panels["confirm"]}, watch_rates

        def cache_miss(*args, **kwargs):
            raise RuntimeError("A1 has a $0 budget and this request has no retained answer")

        original_panels = cli.study_panels
        patches.enter_context(patch.object(cli, "study_panels", groups))
        patches.enter_context(patch.object(cli, "train", partial(training.train, seed=options.seed)))
        readers = RetainedReaders(options.jev_cache, options.mercury_cache)
        patches.enter_context(patch.object(StudyJudge, "_decide", lambda _, *a: readers._decide(*a)))
        patches.enter_context(patch.object(alpha_tune_jev.JevJudge, "_decide", lambda _, *a: readers._decide(*a)))
        patches.enter_context(patch.object(working_score.DrawingReader, "tile", lambda _, raw: readers.tile(raw)))
        patches.enter_context(patch.object(cli, "collect", cache_miss))
        patches.enter_context(patch.object(alpha_tune_jev, "urlopen", cache_miss))
        patches.enter_context(patch.object(working_score, "urlopen", cache_miss))
        try:
            return cli.main(rest)
        finally:
            atomic_json(root / "a1-cache-coverage.json", readers.coverage())


if __name__ == "__main__":
    sys.path.insert(0, str(PRODUCT))
    sys.exit(main())

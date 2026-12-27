"""Launch the written-scene Anima trainer under its native GPU guard."""

import argparse
import os
import re
import sys
import tomllib
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

PRODUCT = Path(__file__).resolve().parents[1]


def main(argv=None):
    runtime = PRODUCT / "anima_phrase_runtime"
    if runtime.is_dir():
        release = version("anima-particle-sliders")
    else:
        runtime = PRODUCT / "research"
        release = tomllib.loads((PRODUCT / "pyproject.toml").read_text())["project"]["version"]
    parser = argparse.ArgumentParser(
        prog="anima-vibe-phrase", allow_abbrev=False,
        description=f"Anima {release} · Train a visual phrase on written scenes under the GPU guard.",
        epilog="Requires Linux, nvidia-smi and a prepared model. Writing prompts and judging pairs may incur "
               "provider charges. Resume in the same directory. Logs go to OUT/runs and the slider to OUT/slider.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {release}")
    parser.add_argument("--vibe", required=True, help="one visual effect phrase")
    parser.add_argument("--model-dir", required=True, type=Path, help="prepared Turbo or non-Turbo model")
    parser.add_argument("--out", required=True, type=Path, help="new or resumed run directory")
    parser.add_argument("--gpu", required=True, help="one physical GPU index or GPU/MIG UUID")
    parser.add_argument(
        "--teachers-only", action="store_true",
        help="stop before capturing targets or training. Review writes a private OUT/teachers.html "
             "with embedded images and prompts. Repeat without this flag to train.",
    )
    parser.add_argument(
        "--review-teachers", action=argparse.BooleanOptionalAction, default=None,
        help="review existing pairs across scenes before training (extra judge calls, no extra renders). "
             "Off by default. Resume keeps the saved policy.",
    )
    args = parser.parse_args(argv)
    phrase = args.vibe.strip()
    if not phrase or phrase.startswith("-") or any(c in phrase for c in "\r\n\0"):
        parser.error("--vibe requires one nonempty phrase")
    if not re.fullmatch(r"[0-9]+|(?:GPU|MIG)-[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", args.gpu):
        parser.error("--gpu requires one physical GPU index or UUID")
    model, out = (path.expanduser().resolve() for path in (args.model_dir, args.out))
    if not model.is_dir():
        parser.error("--model-dir must be a prepared model directory")
    if out == model or (out.exists() and not out.is_dir()):
        parser.error("--out must be a run directory separate from the prepared model")
    if any(os.environ.get(key) for key in ("ANIMA_COMPARISON_ARCHITECTURE", "ANIMA_REGIME_CURVE")):
        parser.error("This command trains an ordinary written-scene run")
    if find_spec("psutil") is None:
        parser.error("Install the Anima vibe extra for the GPU guard")
    guard = runtime / "post-training/guard.py"
    worker = runtime / "vibe-regime/regime.py"
    if not guard.is_file() or not worker.is_file():
        parser.error("The Anima phrase runtime is incomplete")

    # Replace the launcher so that the original guard owns signals, leases,
    # worker limits, logging and the final exit status exactly as in Studio.
    env = dict(os.environ, ANIMA_POST_TRAINING_ROOT=str(out), ANIMA_POST_TRAINING_PRODUCT=str(PRODUCT),
               ANIMA_POST_TRAINING_LEASE="training", ANIMA_POST_TRAINING_SLOT="1",
               SLIDERS_ANIMA_MODEL=str(model), SLIDERS_ANIMA_PYTHON=sys.executable,
               PYTHONPATH=os.pathsep.join((str(guard.parent), str(PRODUCT))))
    if args.review_teachers is not None:
        env["ANIMA_REGIME_REVIEW_TEACHERS"] = "1" if args.review_teachers else "0"
    review = env.get("ANIMA_REGIME_REVIEW_TEACHERS") == "1" or (out / "teacher-review-policy.json").exists()
    if review and (find_spec("particle_sliders_vibe") is None or find_spec("particle_sliders_vibe.teacher_review") is None):
        parser.error("Install the pinned Anima vibe extra to review teachers")
    if args.teachers_only:
        env["ANIMA_REGIME_TEACHERS_ONLY"] = "1"
    else:
        env.pop("ANIMA_REGIME_TEACHERS_ONLY", None)
    os.execve(sys.executable, [sys.executable, "-u", str(guard), args.gpu, str(worker), phrase], env)


if __name__ == "__main__":
    main()

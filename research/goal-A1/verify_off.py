"""Byte-check the released Final Boss RAW at zero against two stored OFF PNGs."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

PRODUCT = Path(__file__).resolve().parents[2]
from parse_run import verified
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("panels", type=Path)
    parser.add_argument("--runtime-product", type=Path, default=PRODUCT,
                        help="clean product checkout whose runtime the release manifest certifies")
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime_product.resolve()))
    from lumen_studio.backends.anima import TurboRuntime
    from release_tools.final_boss_replay import replay
    from release_tools.scheduled_render import render_scheduled
    config = json.loads((PRODUCT/"docs/final-boss-raw192/default.json").read_bytes())
    cases = json.loads(args.panels.read_bytes())["cases"]
    expected = {r["id"]: r for r in cases if r["id"] in ("ranger","smith")}
    if len(expected) != 2:
        raise ValueError("Missing replay case")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(min(1, 19 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    runtime = TurboRuntime(args.model, device="cuda:0", verify=True)
    try:
        replay(runtime, args.raw, config["reference_case"], config)
        rows = []
        for label in ("ranger", "smith"):
            case = expected[label]
            ref = verified(case["off"])
            screen, trace = render_scheduled(runtime, case["request"]["prompt"], case["request"]["seed"],
                                              512, 512, 10, [0.] * 10)
            with BytesIO() as output:
                screen.convert("RGB").save(output, format="PNG")
                actual = hashlib.sha256(output.getvalue()).hexdigest()
            rows.append(dict(case=label, seed=case["request"]["seed"], expected=ref, actual=actual))
            if trace["effective_strengths"] != [0.] * 10:
                raise ValueError("OFF gain differs")
        print(json.dumps(dict(model=runtime.identity, raw=config["checkpoints"][config["recipe"]]["sha256"],
                              gains=[0.] * 10, cases=rows), sort_keys=True))
        if any(row["expected"] != row["actual"] for row in rows):
            raise ValueError("OFF replay differs from stored PNG")
    finally:
        runtime.close()

if __name__ == "__main__":
    main()

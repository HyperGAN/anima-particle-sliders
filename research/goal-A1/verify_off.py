"""Byte-check the released Final Boss RAW at zero against two stored OFF PNGs."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

PRODUCT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PRODUCT))
from lumen_studio.model_profiles import load_runtime
from parse_run import verified
from release_tools.final_boss_replay import replay
from release_tools.scheduled_render import render_scheduled
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("panels", type=Path)
    args = parser.parse_args()
    config = json.loads((PRODUCT/"docs/final-boss-raw192/default.json").read_bytes())
    cases = json.loads(args.panels.read_bytes())["cases"]
    expected = {r["id"]: r for r in cases if r["id"] in ("ranger","smith")}
    if len(expected) != 2:
        raise ValueError("Missing replay case")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(min(1, 19 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    runtime = load_runtime(args.model, device="cuda:0", verify=True)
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

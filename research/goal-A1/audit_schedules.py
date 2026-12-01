"""Compare timed and constant settings on the registered Anima anime RAW and matched images."""

import json
from math import isclose
from pathlib import Path
from statistics import fmean
import sys

PRODUCT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PRODUCT))

from parse_run import read, verified
from release_tools.final_boss_default import scheduled_gains


def main():
    root = Path(sys.argv[1])
    reference = read(PRODUCT / "configs/anima/1990s-anime-reference.json")
    rows = read(root / "strengths.json")
    raw = rows[0]["raw"]
    if verified(raw) != reference["raw_sha256"]:
        raise ValueError("Expected the registered RAW")
    metadata = read(Path(raw["path"]).with_suffix(".scoped.json"))
    matched = None
    grid = []
    for row in rows:
        gains = scheduled_gains(row["profile"], row["alpha"], row["sigmas"])
        if row["raw"] != raw or gains != row["gains"]:
            raise ValueError("RAW or resolved schedule differs")
        cases = []
        observed = []
        for pair in row["pairs"]:
            off, on = pair["case"]["off"], pair["on"]
            cases.append([pair["case"]["prompt"], pair["case"]["seed"], verified(off["output"])])
            gain = on["judgment"]["score"] - off["judgment"]["score"]
            if not isclose(gain, pair["gain"], abs_tol=1e-12):
                raise ValueError("Case gain disagrees with retained readings")
            observed.append({"gain": gain, "on_sha256": verified(on["output"]), "integrity": on["integrity"]["status"]})
        if matched is not None and matched != cases:
            raise ValueError("Different underlying images in schedule comparison")
        matched = cases
        mean = fmean(case["gain"] for case in observed)
        if not isclose(mean, row["mean_gain"], abs_tol=1e-12):
            raise ValueError("Mean gain disagrees with paired readings")
        grid.append({"profile": row["profile"], "alpha": row["alpha"], "gains": gains,
                     "observations": observed, "mean_gain": mean, "status": row["status"]})
    print(json.dumps({"training_seed": metadata["options"]["seed"], "raw_sha256": raw["sha256"],
                      "matched_cases": matched, "grid": grid}, sort_keys=True))


if __name__ == "__main__":
    main()

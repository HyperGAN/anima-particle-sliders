"""Inventory trial identity for all published working-score board entries."""

import argparse
from collections import Counter
import json
from pathlib import Path

from parse_run import read

PRODUCT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    options = parser.parse_args()
    board = read(PRODUCT / "docs/post-training/board-results.json")
    cases = read(options.campaign / "cohort-retest/panels.json")["cases"]
    holdout = read(PRODUCT/"research/goal-A1/panels/boss-held-out.json")
    seen = {(r["request"]["prompt"],r["request"]["seed"]) for r in cases}
    overlap = [i for i, r in enumerate(holdout) if (r["prompt"], r["seed"]) in seen]
    rows, missing = [], []
    for entry in board["entries"]:
        name = entry["name"]
        result = next((root/name/"result.json" for root in (options.campaign/"working-search", options.campaign/"board-search")
                       if (root/name/"result.json").is_file()), None)
        if result is None:
            missing.append(name)
            continue
        summary = read(result)
        raw = summary["raw"]
        meta = read(Path(raw["path"]).with_suffix(".scoped.json"))
        if meta.get("native_RAW_sha256", raw["sha256"]) != raw["sha256"]:
            raise ValueError(f"RAW metadata mismatch in {name}")
        rows.append(dict(name=name, seed=meta["options"]["seed"], raw=raw["sha256"],
                         cache=meta["cache_identity"]["index"]["fingerprint"],
                         step=meta["completed_steps"], total_updates=entry["updates"],
                         g=meta["options"]["learning_rates"], alpha=entry["alpha"]))
    print(json.dumps(dict(published=len(board["entries"]), pending_labels=board["pending"],
                          missing_metadata=missing, seed_counts=dict(Counter(r["seed"] for r in rows)),
                          unique_raws=len({r["raw"] for r in rows}), heldout_overlaps=overlap,
                          rows=rows), sort_keys=True))


if __name__ == "__main__":
    main()

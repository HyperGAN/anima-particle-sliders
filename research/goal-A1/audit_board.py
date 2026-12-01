"""Recompute preserved Anima board rows and identify reusable typed decisions."""

import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path
from statistics import fmean
import sys

PRODUCT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PRODUCT))
from lumen_studio.study import working_score as ws
from lumen_studio.study.objectives import measure_working
from parse_run import verified, read
from retained import RetainedReaders


def audit(campaign, subdir, entry, cases, panel, extra_jev, extra_mercury):
    directory = campaign / subdir
    result = read(directory / "result.json")
    ranking = read(directory / "ranking" / (result["alpha"].hex() + ".json"))
    if result["version"] != ws.VERSION or result["alpha"] != entry["alpha"]:
        raise ValueError("Historical objective or selected alpha differs")
    checksum = verified(result["raw"])
    if checksum != ranking["raw"] or ranking["alpha"] != result["alpha"] or set(ranking["rows"]) != set(panel):
        raise ValueError("Ranking does not bind expected RAW, alpha and panel")
    raw_meta = read(Path(result["raw"]["path"]).with_suffix(".scoped.json"))
    if raw_meta["ema_decay"] is not None:
        raise ValueError("Archived checkpoint uses weight averaging")
    trials = []
    for name, row in ranking["rows"].items():
        verified(cases[name]["off"])
        verified(row["on"])
        quality = ws.quality(row["broken"], row["off_broken"], row["one_figure"], row["figure"])
        expected = ws.score_case(row["boss"], row["original"], quality, row["recolored"])
        if not isclose(row["case"], expected, abs_tol=1e-12):
            raise ValueError("Case differs from the registered product score")
        trials.append(dict(case=dict(prompt=cases[name]["request"]["prompt"], seed=cases[name]["request"]["seed"],
                                     off=dict(output=cases[name]["off"])), on=dict(output=row["on"])))
    for pair in ranking["pairs"]:
        if pair["images"] != [ranking["rows"][n]["on"]["sha256"] for n in pair["cases"]]:
            raise ValueError("Design vote names a different image")
        if not isclose(pair["repeat"], fmean(pair[k]["value"] for k in ("forward","reverse")), abs_tol=1e-12):
            raise ValueError("Image-order reduction differs")
    score = ws.working_score({k:v["case"] for k,v in ranking["rows"].items()}, ranking["pairs"])
    if not isclose(100*score, entry["score"], abs_tol=1e-10) or not isclose(score, result["score"], abs_tol=1e-12):
        raise ValueError("Recomputed score differs from leaderboard")
    stores = [directory/"judgments", campaign/"working-metric/judgments", campaign/"cohort-retest/judgments"]
    stores.extend(extra_jev)
    stores += [q for folder in list(stores) for q in sorted(folder.glob("http-retry-*"))]
    readers = RetainedReaders(stores, [campaign/"working-search/drawing-receipts", *extra_mercury])
    replay = measure_working(trials, readers, readers)
    if replay["score"] is not None and not isclose(replay["score"], score, abs_tol=1e-12):
        raise ValueError("Cached product score differs from archived score")
    return dict(teacher_cache_sha256=raw_meta["cache_identity"]["index"]["fingerprint"], name=entry["name"], training_seed=raw_meta["options"]["seed"], updates=entry["updates"],
                alpha=result["alpha"], raw_sha256=checksum, panel="historical development",
                recomputed_score_100=100*score, per_case={k:v["case"] for k,v in ranking["rows"].items()},
                structural_counts=dict(Counter(r["status"] for r in entry["structure"]["checks"].values())),
                mean_recolored_percent=entry["recolored"], design_pairs=len(ranking["pairs"]),
                exact_cache_score_100=None if replay["score"] is None else 100*replay["score"],
                cache=readers.coverage())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--jev-cache", type=Path, action="append", default=[])
    parser.add_argument("--mercury-cache", type=Path, action="append", default=[])
    args = parser.parse_args()
    published = read(PRODUCT/"docs/post-training/board-results.json")["entries"]
    board = {r["name"]:r for r in published}
    panels = read(args.campaign/"cohort-retest/panels.json")
    cases = {r["id"]:r for r in panels["cases"]}
    rows = []
    for key in ("late-cues","pg012-late-cues-control","parent-0","continued-12",published[0]["name"]):
        prefix = "working-search" if (args.campaign/"working-search"/key/"result.json").exists() else "board-search"
        rows.append(audit(args.campaign, Path(prefix)/key, board[key], cases, panels["panels"]["ranking"], args.jev_cache, args.mercury_cache))
    print(json.dumps(rows, sort_keys=True))

if __name__ == "__main__":
    main()

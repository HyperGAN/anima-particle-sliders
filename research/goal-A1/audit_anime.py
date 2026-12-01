"""Check the registered anime reference and a later constant-alpha replay on the same RAW."""

import json
from pathlib import Path
from statistics import fmean
import sys

PRODUCT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PRODUCT))
from parse_run import parse, read, verified


def main():
    reference = read(PRODUCT/"configs/anima/1990s-anime-reference.json")
    recipe = read(PRODUCT/"configs/anima/study-recipes.json")["concepts"]["1990s anime"]
    result = parse(PRODUCT, Path(sys.argv[1]))
    if result["raw_sha256"] != reference["raw_sha256"] or result["teacher_cache_sha256"] != recipe["frozen_cache"]:
        raise ValueError("Expected the registered reference RAW and teacher cache")
    native = result["metrics"]["cases"]
    cases = reference["cases"]
    if [r["off_sha256"] for r in native] != [r["off_sha256"] for r in cases]:
        raise ValueError("The comparison did not use identical OFF images")
    probe_rows = {}
    identities = None
    for trial in read(Path(sys.argv[1])/"strengths.json"):
        if trial["alpha"] not in (reference["alpha"]/2, reference["alpha"], result["alpha"]/2, result["alpha"]):
            continue
        if trial["raw"]["sha256"] != result["raw_sha256"] or trial["gains"] != [trial["alpha"]] * 10:
            raise ValueError("Alpha probe has a different RAW or schedule")
        matched = [(pair["case"]["prompt"], pair["case"]["seed"], verified(pair["case"]["off"]["output"]))
                   for pair in trial["pairs"]]
        if identities is not None and identities != matched:
            raise ValueError("Alpha probes do not use matched cases")
        identities = matched
        for pair in trial["pairs"]:
            verified(pair["on"]["output"])
        probe_rows[trial["alpha"]] = dict(mean_gain=trial["mean_gain"], integrity=trial["status"], cases=len(matched))
    print(json.dumps(dict(search_probes=probe_rows, training_seed=read(Path(read(Path(sys.argv[1])/"training-selection.json")["raw"]["path"]).with_suffix(".scoped.json"))["options"]["seed"],
                          published_alpha=reference["alpha"], published_gain=fmean(r["on_score"]-r["off_score"] for r in cases),
                          rates=recipe["rates"], published_cases=cases, frozen_raw_replay=result), sort_keys=True))

if __name__ == "__main__":
    main()

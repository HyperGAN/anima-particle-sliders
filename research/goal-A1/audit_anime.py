"""Check the registered anime reference and a later constant-alpha replay on the same RAW."""

import json
from pathlib import Path
from statistics import fmean
import sys

PRODUCT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PRODUCT))
from parse_run import parse, read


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
    print(json.dumps(dict(training_seed=read(Path(read(Path(sys.argv[1])/"training-selection.json")["raw"]["path"]).with_suffix(".scoped.json"))["options"]["seed"],
                          published_alpha=reference["alpha"], published_gain=fmean(r["on_score"]-r["off_score"] for r in cases),
                          rates=recipe["rates"], published_cases=cases, frozen_raw_replay=result), sort_keys=True))

if __name__ == "__main__":
    main()

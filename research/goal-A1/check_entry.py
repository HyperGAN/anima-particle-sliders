"""Check the frozen-input identity and cached OFF readings required to start a study."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

PRODUCT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PRODUCT))

from lumen_studio.contracts import digest
from lumen_studio.core_source import verify_core
from lumen_studio.provenance import model_identity, verify_environment
from lumen_studio.study.outputs import Outputs
from lumen_studio.vibe import validate_manifest
from particle_sliders.candidate_failure import FileRecord
from parse_run import read, verified
from retained import RetainedReaders


def check_manifest(path, current_model, config):
    manifest = read(path)
    validate_manifest(manifest)
    recorded = manifest["collection_identity"]
    return {
        "sha256": manifest["sha256"],
        "rows": len(manifest["rows"]),
        "model": recorded["model"],
        "matches_current_model": recorded["model"] == current_model,
        "matches_teacher_config": recorded["teacher_config"] == digest(config),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--boss-panels", required=True, type=Path)
    parser.add_argument("--boss-manifest", required=True, type=Path)
    parser.add_argument("--anime-validation", required=True, type=Path)
    parser.add_argument("--anime-manifest", required=True, type=Path)
    parser.add_argument("--jev-cache", type=Path, action="append", required=True)
    args = parser.parse_args()
    verify_core()
    verify_environment()
    current_model = model_identity(args.model)
    spec = read(PRODUCT / "configs/anima/adult-study.json")
    boss = [(row["request"], row["off"]) for row in read(args.boss_panels)["cases"]]
    anime = [(case, case["off"]["output"]) for group in read(args.anime_validation).values() for case in group]
    result = {}
    with TemporaryDirectory() as tempdir:
        for concept, rows, manifest in (
            ("Final Boss", boss, args.boss_manifest),
            ("1990s anime", anime, args.anime_manifest),
        ):
            cache = RetainedReaders(args.jev_cache, [])
            config = spec["concepts"][concept]
            outputs = Outputs(Path(tempdir), None, concept, config["effect"])
            outputs.judge = cache
            outputs.integrity.judge = cache
            calibration = outputs.integrity.calibrate()
            readings = []
            seen = set()
            for case, asset in rows:
                sha = verified(asset)
                if sha in seen:
                    continue
                seen.add(sha)
                rated = outputs.score(FileRecord(**asset))
                readings.append({
                    "seed": case["seed"],
                    "off_sha256": sha,
                    "effect": rated["judgment"]["score"],
                    "integrity": rated["integrity"]["status"],
                })
            result[concept] = {
                "manifest": check_manifest(manifest, current_model, config),
                "calibration": calibration["passed"],
                "calibration_cases": calibration["cases"],
                "off": readings,
                "coverage": cache.coverage(),
            }
    print(json.dumps({"current_model": current_model, "concepts": result}, sort_keys=True))


if __name__ == "__main__":
    main()

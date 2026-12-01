"""Check the frozen-input identity and cached OFF readings required to start a study."""

import argparse
import json
import os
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


def inventory(roots, concepts, model):
    # The studies live in named Anima campaign directories on each archive volume.
    skip = {".git", "__pycache__", "site-packages", ".venv", "env", "venv", "node_modules",
            "images", "samples", "model", "judgments", "drawing-receipts", "jev", "mercury"}
    manifests = {}
    for root in roots:
        for campaign in sorted(root.glob("*anima*")):
            for folder, directories, files in os.walk(campaign):
                directories[:] = [d for d in directories if d not in skip]
                if "manifest.json" not in files:
                    continue
                path = Path(folder) / "manifest.json"
                record = read(path)
                identity = record.get("collection_identity") if isinstance(record, dict) else None
                if not isinstance(identity, dict) or identity.get("vibe") not in concepts:
                    continue
                recorded_model = identity.get("model")
                if not isinstance(recorded_model, dict):
                    continue
                validate_manifest(record)
                manifests.setdefault(record["sha256"], {
                    "concept": identity["vibe"],
                    "model": recorded_model,
                    "matches_current_model": recorded_model == model,
                    "path": str(path),
                })
    return manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--boss-panels", required=True, type=Path)
    parser.add_argument("--boss-manifest", required=True, type=Path)
    parser.add_argument("--anime-validation", required=True, type=Path)
    parser.add_argument("--anime-manifest", required=True, type=Path)
    parser.add_argument("--jev-cache", type=Path, action="append", required=True)
    parser.add_argument("--manifest-root", type=Path, action="append", default=[])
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
    print(json.dumps({"current_model": current_model, "concepts": result,
                      "inventory": inventory(args.manifest_root, result, current_model)}, sort_keys=True))


if __name__ == "__main__":
    main()

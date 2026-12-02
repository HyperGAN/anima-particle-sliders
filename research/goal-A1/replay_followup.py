"""Check the published Boss responses and accounting, optionally reread the two anime caches."""

import argparse
from decimal import Decimal
import gzip
import hashlib
from math import isclose
from statistics import fmean, stdev
import json
from pathlib import Path

from particle_sliders import alpha_tune_jev as jev


def read(path):
    return json.loads(path.read_bytes())


def verify_decision(key, row, receipt):
    request, response = receipt["request"], receipt["response"]
    if (
        receipt["status"] != row["status"]
        or jev._digest(request) != key
        or response["model"] != row["revision"]
        or response["usage"] != row["usage"]
        or jev._digest(response) != receipt["response_sha256"]
    ):
        raise ValueError("Bound Jev request, response or usage differs")
    if receipt["status"] == "ok":
        if response["model"] != "typesafe/jev-1.14-20261014":
            raise ValueError("Jev decision revision differs")
        return jev._response_values(response, request["questions"])
    return {}


def verify(receipts):
    accounting = read(receipts / "accounting.json")
    tariff = read(receipts / "jev-tariff.json")["selected_model"]
    boss = read(receipts / "boss-off.json")
    price = Decimal(str(tariff["pricing"]["prompt"])) * 1000
    rows = {row["key"]: row for row in accounting["calls"]}
    if len(rows) != accounting["attempts"] or len(rows) != len(accounting["calls"]):
        raise ValueError("Distinct request counts disagree")
    reported = Decimal(0)
    liability = 0
    for row in rows.values():
        usage = row.get("usage") or {}
        reported += Decimal(str(usage.get("estimated_cost", 0))) * 10**9
        lower = Decimal(str(usage.get("input_tokens", 0))) * price
        if row["liability"] < lower or not 0 <= row["liability"] <= row["reserved"]:
            raise ValueError("Attempt exceeds its recorded liability or reservation")
        liability += row["liability"]
    if (reported, liability) != (
        accounting["provider_reported_nano_usd"],
        accounting["upper_nano_usd"],
    ):
        raise ValueError("Provider estimate or upper-bound total disagrees")
    new_keys = {r["request_sha256"] for r in boss["resolved"]}
    if (
        new_keys != set(boss["before"]["jev"]["missing"])
        or boss["after"]["jev"]["missing"]
    ):
        raise ValueError("Recovered requests differ from the recorded Boss entry gap")
    for case in boss["resolved"]:
        key = case["request_sha256"]
        receipt = read(receipts / "boss-off" / f"{key}.json")
        answers = verify_decision(key, rows[key], receipt)
        if (
            rows[key]["unit"] != "boss-off"
            or receipt["request"]["images"][0]["sha256"] != case["off_sha256"]
            or answers["effect"] != case["effect"]
        ):
            raise ValueError("Boss OFF image or effect differs")
    expected = {k for k, r in rows.items() if k not in new_keys and r["status"] == "ok"}
    packed = receipts / "native-jev-responses.jsonl.gz"
    matched = set()
    if packed.exists():
        with gzip.open(packed, "rt") as stream:
            for line in stream:
                item = json.loads(line)
                key = item["key"]
                if key in matched or key in new_keys:
                    raise ValueError("Duplicate packed Jev key")
                if verify_decision(key, rows[key], item["receipt"]):
                    matched.add(key)
    if matched != expected:
        raise ValueError("Some successful native Jev decisions lack receipts")
    return len(new_keys), len(rows), reported / 10**9, Decimal(liability) / 10**9


def verify_samples(receipts):
    product = Path(__file__).resolve().parents[2]
    reference = read(product / "configs/anima/1990s-anime-reference.json")
    sample_dir = receipts / "samples"
    cases = {r["seed"]: r for r in reference["cases"]}

    def check_png(name, expected):
        with (sample_dir / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Changed sample {name}")

    for seed, ref in cases.items():
        check_png(f"{seed}-off.png", ref["off_sha256"])
        check_png(f"{seed}-published.png", ref["on_sha256"])
    scores = []
    for path in sorted(receipts.glob("native-anime-seed-*.json")):
        fit = read(path)
        final = fit.get("confirmation", {})
        if "score" not in final:
            continue
        seed = fit["training_seed"]
        rows = final["metrics"]["cases"]
        if len(rows) != len(cases) or {r["seed"] for r in rows} != set(cases):
            raise ValueError("Confirmation uses different cases")
        for r in rows:
            ref = cases[r["seed"]]
            if (
                jev._digest(r["prompt"]) != ref["prompt_sha256"]
                or r["off"] != ref["off_score"]
                or r["off_sha256"] != ref["off_sha256"]
            ):
                raise ValueError("Confirmation uses a different OFF or prompt")
            check_png(f"{r['seed']}-fit-{seed}.png", r["on_sha256"])
        measured = fmean(r["on"] - r["off"] for r in rows)
        if not isclose(measured, final["score"]["per_seed"][0], abs_tol=1e-12):
            raise ValueError("Published seed gain differs from matched cases")
        scores.append(measured)
    combined = receipts / "native-anime-comparison.json"
    if combined.exists():
        summary = read(combined)
        expected = [
            r["confirmation_gain"]
            for r in sorted(summary["rows"], key=lambda r: r["training_seed"])
        ]
        if (
            len(scores) != 3
            or expected != scores
            or summary["training_seeds"] != [1, 2, 3]
            or not isclose(summary["across_seed_mean"], fmean(scores), abs_tol=1e-12)
            or not isclose(
                summary["across_seed_sample_sd"], stdev(scores), abs_tol=1e-12
            )
        ):
            raise ValueError("Aggregate gain or sample SD differs from the three fits")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument(
        "--anime-caches", nargs=2, metavar=("ARCHIVED", "CURRENT"), type=Path
    )
    parser.add_argument(
        "--boss-caches",
        nargs=3,
        metavar=("ARCHIVED_BASE", "ARCHIVED_LATE_CUE", "CURRENT"),
        type=Path,
    )
    args = parser.parse_args()
    recovered, attempts, reported, upper = verify(args.receipts)
    print(
        f"{recovered} Boss OFF responses verified; {attempts} total attempts; "
        f"provider estimated USD {reported:f}; upper USD {upper:f}."
    )
    if (args.receipts / "samples").is_dir():
        print(
            "Verified matched samples and gains for",
            len(verify_samples(args.receipts)),
            "native fits.",
        )
    if args.anime_caches:
        from compare_prepared import compare

        if compare(*args.anime_caches) != read(
            args.receipts / "native-anime-preparation.json"
        ):
            raise ValueError("Recomputed native anime cache comparison differs")
        print("Native anime field and image comparison reproduced.")

    if args.boss_caches:
        from compare_prepared import compare

        archived_base, archived_cues, current = args.boss_caches
        proof = read(args.receipts / "native-boss-preparation.json")
        if (
            compare(archived_base, current) != proof["archived_base_cache_comparison"]
            or compare(archived_cues, current, "boss-targets")
            != proof["archived_late_cue_comparison"]
        ):
            raise ValueError("Recomputed native Boss cache comparison differs")
        print("Native Boss base and late-cue comparisons reproduced.")

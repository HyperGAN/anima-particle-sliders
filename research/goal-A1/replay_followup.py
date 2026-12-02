"""Check the published Boss responses and accounting, optionally reread the two anime caches."""

import argparse
from decimal import Decimal
import gzip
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument(
        "--anime-caches", nargs=2, metavar=("ARCHIVED", "CURRENT"), type=Path
    )
    args = parser.parse_args()
    recovered, attempts, reported, upper = verify(args.receipts)
    print(
        f"{recovered} Boss OFF responses verified; {attempts} total attempts; "
        f"provider estimated USD {reported:f}; upper USD {upper:f}."
    )
    if args.anime_caches:
        from compare_prepared import compare

        if compare(*args.anime_caches) != read(
            args.receipts / "native-anime-preparation.json"
        ):
            raise ValueError("Recomputed native anime cache comparison differs")
        print("Native anime field and image comparison reproduced.")

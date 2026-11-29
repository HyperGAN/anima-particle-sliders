"""Qualify matched teachers and rank the survivors by visible phrase strength."""

LIMIT = 16
MIN_VIBE_SCORE = 0.75
MAX_NEUTRAL_SCORE = 0.35
MIN_QUALITY = 0.5


def unit(value):
    return type(value) in (float, int) and 0 <= value <= 1


def qualifies(option):
    return (option.get("baseline_structure") == option.get("candidate_structure") == "pass"
            and all(unit(option.get(key)) for key in ("original", "boss", "quality", "matched"))
            and option["original"] <= MAX_NEUTRAL_SCORE and option["boss"] >= MIN_VIBE_SCORE
            and option["boss"] > option["original"] and option["quality"] >= MIN_QUALITY
            and option["matched"] >= MIN_QUALITY)


def select_teachers(rounds, scenes, limit=LIMIT):
    """Resolve ties by recorded order across all admitted treatments."""
    ranked = []
    for row in rounds:
        row["chosen"] = None
        eligible = [o for o in row["options"] if qualifies(o)]
        if eligible:
            ranked.append((row, max(eligible, key=lambda o: o["boss"])))

    kept = {}
    for row, option in sorted(ranked, key=lambda pair: pair[1]["boss"], reverse=True):
        name = row["scene"]
        if name in kept:
            continue
        neutral = row["neutral"]
        row["chosen"] = option["positive"]
        kept[name] = dict(
            neutral=scenes[name]["neutral"], positive=option["positive"], explicit=option["explicit"],
            seed=row["seed"], framing=row["framing"], boss=option["boss"], case=option.get("case"),
            neutral_image={k: neutral[k] for k in ("path", "sha256")},
            positive_image={k: option["image"][k] for k in ("path", "sha256")})
        if len(kept) == limit:
            break
    return kept

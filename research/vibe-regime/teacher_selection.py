"""Qualify matched teachers and rank the survivors by visible phrase strength."""

from teacher_checks import MIN_CHECK, verdict

LIMIT = 16
MIN_VIBE_SCORE = 0.75
MAX_NEUTRAL_SCORE = 0.35
MIN_QUALITY = 0.5


def unit(value):
    return type(value) in (float, int) and 0 <= value <= 1


def eligible_for_checks(option, minimum_score=MIN_VIBE_SCORE, *, profile=None):
    minimum_quality = MIN_CHECK if profile else MIN_QUALITY
    if profile:
        minimum_score = max(MIN_VIBE_SCORE, minimum_score)
    return (option.get("reading_status") != "unmeasured"
            and option.get("baseline_structure") == option.get("candidate_structure") == "pass"
            and all(unit(option.get(key)) for key in ("original", "boss", "quality", "matched"))
            and option["original"] <= MAX_NEUTRAL_SCORE and option["boss"] >= minimum_score
            and option["boss"] > option["original"] and option["quality"] >= minimum_quality
            and option["matched"] >= minimum_quality)


def qualifies(option, minimum_score=MIN_VIBE_SCORE, *, profile=None):
    if not eligible_for_checks(option, minimum_score, profile=profile):
        return False
    return not profile or (option.get("reading_status") == "measured"
                           and verdict(profile, option.get("checks")) == "pass")


def teacher(row, option, scenes):
    """Build the same native target inputs for an admission or a reviewed replacement."""
    pair = dict(
        neutral=scenes[row["scene"]]["neutral"], positive=option["positive"],
        seed=row["seed"], framing=row["framing"], boss=option["boss"], case=option.get("case"),
        neutral_image={k: row["neutral"][k] for k in ("path", "sha256")},
        positive_image={k: option["image"][k] for k in ("path", "sha256")})
    if "explicit" in option:
        # Preserve exact historical receipts for frozen caches.
        pair["explicit"] = option["explicit"]
    return pair


def select_teachers(rounds, scenes, limit=LIMIT, *, minimum_score=MIN_VIBE_SCORE, retained=None, profile=None):
    """Keep previously admitted pairs, then fill open slots in score order."""
    retained = retained or {}
    ranked = []
    for row in rounds:
        row["chosen"] = None
        prior = retained.get(row["scene"])
        eligible = [o for o in row["options"] if qualifies(o, minimum_score, profile=profile) and (
            prior is None or (prior["seed"], prior["positive"], prior.get("explicit"))
            == (row["seed"], o["positive"], o.get("explicit"))
        )]
        if eligible:
            ranked.append((row, max(eligible, key=lambda o: o["boss"])))

    kept = {}
    for row, option in sorted(ranked, key=lambda pair: (pair[0]["scene"] in retained, pair[1]["boss"]), reverse=True):
        name = row["scene"]
        if name in kept:
            continue
        row["chosen"] = option["positive"]
        kept[name] = teacher(row, option, scenes)
        if len(kept) == limit:
            break
    if any(kept.get(name) != pair for name, pair in retained.items()):
        raise ValueError("A previously admitted teacher differs from its saved decision")
    return kept


def unmeasured_attempt(row):
    return row.get("starting_status") == "unmeasured" or (
        bool(row["options"]) and all(option["reading_status"] == "unmeasured" for option in row["options"])
    )


def admit_reading(state, rounds, row, scenes, kept, limit, *, first_measurement):
    """An attempt enters the batch once. A later reading may still qualify its scene."""
    if len(kept) == limit or unmeasured_attempt(row):
        return kept
    if row["scene"] not in kept:
        added = select_teachers([row], scenes, limit - len(kept), minimum_score=state["minimum_score"] / 100)
        state["admitted"] += len(added)
        kept.update(added)
    if not first_measurement:
        return kept
    state["attempts"] += 1
    if state["attempts"] == state["batch_size"]:
        if state["admitted"] == 0 and state["minimum_score"] > 0:
            old = state["minimum_score"]
            state["minimum_score"] = max(0, old - 5)
            state["changes"].append(dict(after=len(rounds), previous=old, current=state["minimum_score"]))
            kept = select_teachers(rounds, scenes, limit, minimum_score=state["minimum_score"] / 100, retained=kept)
        state.update(attempts=0, admitted=0)
    return kept


def adaptive_selection(state, prior_rounds, new_rows, scenes, kept, limit):
    """Record new scene attempts in order, including any that still await a reading."""
    for row in new_rows:
        row["chosen"] = None
        prior_rounds.append(row)
        kept = admit_reading(state, prior_rounds, row, scenes, kept, limit, first_measurement=True)
    return kept

"""Extract A1 pins, per-image readings and the score of one completed native run."""

import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import fmean


def read(path):
    return json.loads(Path(path).read_bytes())


def verified(record):
    path = Path(record["path"])
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != record["sha256"] or path.stat().st_size != record["bytes"]:
        raise ValueError(f"Changed artifact {path.name}")
    return checksum


def parse(prod, out=None):
    pin = read(Path(prod) / "lumen_studio/engine-source.json")
    result = {"core_commit": pin["source_commit"], "particlegan": pin["pg_version"]}
    if out is None:
        return result
    out = Path(out)
    outcome = read(out / "outcome.json")
    train = read(out / "training-selection.json")
    reserved = read(out / "confirmation-selection.json")
    final = outcome["confirmation"]
    strength = reserved["strength"]
    raw = train["raw"]
    if (outcome["selection"] != "raw" or outcome["ema_decay"] is not None
            or outcome["particlegan"] != result["particlegan"]
            or outcome["strength"] != strength or outcome["rates"] != train["rates"]
            or reserved["rates"] != train["rates"] or outcome["selected_step"] != reserved["selected_step"]
            or strength["raw"] != raw or final["raw"] != raw
            or any(final[k] != strength[k] for k in ("alpha", "profile", "gains", "sigmas"))
            or strength["profile"] != "constant" or strength["gains"] != [strength["alpha"]] * 10):
        raise ValueError("Run pins, training selection, constant strength or confirmation disagree")
    result.update(teacher_cache_sha256=outcome["teacher_cache"], raw_sha256=verified(raw),
                  alpha=strength["alpha"], gains=strength["gains"], steps=reserved["selected_step"])
    # Stock training-config.json's 'data' is a manifest digest. The actual cache key is
    # on the outcome, and can be checked against the frozen cache's own index.
    cache_index = out / "frozen" / ("boss-targets" if (out / "frozen/boss-targets").is_dir() else "targets") / "index.json"
    if cache_index.exists() and read(cache_index)["fingerprint"] != result["teacher_cache_sha256"]:
        raise ValueError("Frozen target index differs from outcome")
    cases = []
    for pair in final["pairs"]:
        case, on = pair["case"], pair["on"]
        off = case["off"]
        cases.append(dict(prompt=case["prompt"], seed=case["seed"], off_sha256=verified(off["output"]),
                          on_sha256=verified(on["output"]), integrity=on["integrity"]["status"],
                          off=off["judgment"]["score"], on=on["judgment"]["score"]))
    if not cases or any(r[k] is None for r in cases for k in ("off", "on")):
        raise ValueError("Missing paired effect reading")
    metrics = {"cases": cases, "integrity": final["status"]}
    if outcome["vibe"].casefold() == "final boss":
        from lumen_studio.study.objectives import WORKING_BOSS, bound_protocol
        from lumen_studio.study.working_score import working_score
        from lumen_studio.contracts import digest
        if final["objective"] != WORKING_BOSS or strength["objective"] != WORKING_BOSS:
            raise ValueError("A1 requires the working Boss objective")
        proof = read(final["design_observation"])
        measurement = proof["measurement"]
        binding = dict(protocol=bound_protocol(WORKING_BOSS), raw=raw["sha256"], gains=strength["gains"],
                       cases=[[r["prompt"], r["seed"], r["off_sha256"], r["on_sha256"]] for r in cases])
        if proof["identity"] != binding or digest(measurement) != proof["measurement_sha256"]:
            raise ValueError("Working measurements do not bind the RAW and cases")
        rows = measurement["rows"]
        value = working_score({k:v["case"] for k,v in rows.items()}, measurement["pairs"])
        if value is None or not isclose(value, final["objective_score"], abs_tol=1e-12):
            raise ValueError("Incomplete or inconsistent working Boss panel")
        name, score = WORKING_BOSS, 100 * value
        metrics.update(working=rows, repeats=measurement["pairs"])
    elif outcome["vibe"].casefold() == "1990s anime":
        name, score = "matched_intended_effect", fmean(r["on"] - r["off"] for r in cases)
        if not isclose(score, final["mean_gain"], abs_tol=1e-12):
            raise ValueError("Mismatched intended-effect mean")
    else:
        raise ValueError("Unsupported A1 concept")
    result.update(score=dict(name=name, per_seed=[score], off=[r["off"] for r in cases],
                             on=[r["on"] for r in cases]), metrics=metrics)
    return result

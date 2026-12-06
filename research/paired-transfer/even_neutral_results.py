"""Validate sources, native artifacts, train/test separation and paired contrasts."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean, stdev

from safetensors import safe_open

from even_neutral_study import AFFINE, ARMS, EFFECTS, EVEN, FAMILIES, GATED, MAG, ODD, SEEDS, path_for, rows
from portable_critic_screen import receipt


def read(path):
    return json.loads(path.read_text())


def verify(path, row, *, fit_seed=1):
    seed, family, effect, arm, steps = row
    item = receipt(path, seed, effect, arm, steps, generator_rate_factor=2, fit_seed=fit_seed)
    if "score" not in item:
        return item
    d = read(path)
    bundle = path.with_suffix(".weights")
    scoped = read(bundle/"raw.scoped.json")
    sel = d["training_selection"]
    if not (d["off_bit_exact"] and d["backbone"] == family and d["trajectory_schedule"] == "studio10"
            and len(d["teacher_timesteps"]) == 10 and sel["exposed_rows"] == 320
            and sel["family_counts"] == [4]*4 and d["geometry"]["neutral_field"] == arm
            and not d["geometry"]["spatial_mask"] and d["curved_teacher"]["effect"] == effect
            and (effect != GATED or d["curved_teacher"]["gate_channel"] == 2)
            and .975 < d["train_norm"]["actual"] / d["train_norm"]["reference"] < 1.025):
        raise ValueError(f"Different population, method, teacher energy or OFF effect in {path}")
    parameters = scoped["initialization"]["parameter_policies"]
    protected = [(v["name"],v["after_sha256"]) for v in parameters if v["name"] != "adapter.neutral_field.feature_weight"]
    learnable = [v for v in parameters if v["name"].startswith("adapter.neutral_field.")]
    expected_shapes = {"weight":[8, 8], "bias":[8]}
    if arm != AFFINE:
        expected_shapes["feature_weight"] = [8, 8]
    if {p["name"].split(".")[-1]:p["shape"] for p in learnable} != expected_shapes:
        raise ValueError("Different neutral feature shape")
    with safe_open(bundle/"raw.safetensors", framework="pt", device="cpu") as h:
        for p in learnable:
            expected_zero = sha256(bytes(4*math.prod(p["shape"]))).hexdigest()
            tensor = h.get_tensor(p["name"].removeprefix("adapter."))
            if not (p["after_sha256"] == expected_zero and tensor.isfinite().all() and tensor.norm().item() > 0):
                raise ValueError(f"Neutral field did not move from zero in {path} for {p['name']}")
    return dict(score=item["score"], nominal=d["unit"]["score"], dial=d["selected"]["strength"],
                half_transition=d["selected"]["half_inside"], full_transition=d["selected"]["full_inside"],
                half_integrity=d["selected"]["half_match"], full_integrity=d["selected"]["full_match"],
                exact_off=True, raw=item["raw"], record=item["receipt"], inputs=item["inputs"],
                teacher=item["teacher"], data=item["data"], critic=item["critic_parameters"], sigma=item["sigma"],
                model=item["model"], common_init=sha256(json.dumps(sorted(protected)).encode()).hexdigest(),
                seconds=d["seconds"])


def contrast(results, arm, key):
    ds = [group[EVEN][key] - group[arm][key] for group in results]
    margin = 4.302652729696142 * stdev(ds) / math.sqrt(3)
    return dict(differences=ds, mean=fmean(ds), ci95=[fmean(ds)-margin, fmean(ds)+margin],
                wins=sum(v>0 for v in ds))


def summarize(root, pilot):
    groups = defaultdict(dict)
    for row in rows(pilot):
        seed, family, effect, arm, _ = row
        groups[(seed, family, effect)][arm] = verify(path_for(root, row), row)
    for group in groups.values():
        good = [r for r in group.values() if "score" in r]
        for k in ("teacher","inputs","data","sigma","critic","common_init","model"):
            if good and any(r[k]!=good[0][k] for r in good[1:]):
                raise ValueError(f"Matched arms differ on {k}")
    if pilot and any("score" not in r for g in groups.values() for r in g.values()):
        raise ValueError("A pilot diverged")
    results = {f"{seed}/{f}/{e}":d for (seed,f,e),d in groups.items()}
    (root/("pilot-audit.json" if pilot else "evidence.json")).write_text(json.dumps(results, indent=2)+"\n")
    if pilot:
        return
    cells = {}
    for family in FAMILIES:
        cells[family] = {}
        for effect in EFFECTS:
            members = [groups[(seed,family,effect)] for seed in SEEDS]
            if any("score" not in g[a] for g in members for a in ARMS):
                cells[family][effect] = dict(complete=False)
                continue
            metrics = ("score","nominal","half_transition","full_transition","half_integrity","full_integrity")
            stats = {a:{k:fmean(g[a][k] for g in members) for k in metrics} for a in ARMS}
            contrasts = {a:{k:contrast(members,a,k) for k in ("score","nominal")} for a in (AFFINE,ODD)}
            passes = all(v["score"]["mean"] >= 5 and v["score"]["wins"] == 3 for v in contrasts.values())
            cells[family][effect] = dict(complete=True, means=stats, contrasts=contrasts,
                                         passes_primary=passes, signed_retained=contrasts[AFFINE]["score"]["mean"] >= -2)
    (root/"decision.json").write_text(json.dumps(cells, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--stage",choices=("pilot","confirmation"),required=True)
    args=p.parse_args()
    summarize(args.root,args.stage=="pilot")

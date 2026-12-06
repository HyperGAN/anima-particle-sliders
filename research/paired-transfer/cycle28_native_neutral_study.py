"""Run and validate the registered native-neutral readout study under shared GPU limits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import fcntl
import json
from pathlib import Path
import os
import sys
from statistics import fmean

import torch
from safetensors import safe_open
from even_neutral_results import contrast
from even_neutral_study import FAMILIES, path_for
from portable_critic_screen import receipt

HERE = Path(__file__).resolve().parent
BASE, EVEN, ODD = ARMS = ("baseline", "cycle28-neutral-even", "cycle28-neutral-odd")
MAG, CROSS = "field-magnitude", "field-two-channel-product"
SEEDS = (805019, 806113, 807241)
METRICS = ("nominal", "calibrated", "half_effect", "full_effect", "half_integrity", "full_integrity")


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    new = path.with_suffix(".part")
    new.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    new.replace(path)


def rows(pilot):
    return [(s,f,e,a,1 if pilot else 448) for s in ((804017,) if pilot else SEEDS)
            for f in FAMILIES for e in ((MAG,) if pilot else (MAG,CROSS)) for a in ARMS]


def verify(root, entry):
    seed, family, effect, arm, steps = entry
    path = path_for(root, entry)
    row = receipt(path, seed, effect, arm, steps, generator_rate_factor=1, fit_seed=1)
    if "score" not in row:
        return row
    d = read(path)
    check = d["cycle28_readout_check"]
    geo = d["geometry"]
    if (not check["fresh_exact"] or not d["off_bit_exact"] or d["backbone"] != family
            or d["geometry"].get("neutral_readout") != (None if arm == BASE else arm)
            or not geo["spectral_norm"] or not geo["per_position"] or geo["critic_width"] != 128
            or geo["hidden_layers"] != 2 or geo["rank"] != 16 or geo["branch_width"] != 96
            or geo["particles"] != 256 or geo["condition"] != "target-neutral" or not check["projection_names"]
            or check["extra_parameters"] != (0 if arm == BASE else 136)
            or len(d["teacher_timesteps"]) != 10 or d["training_selection"]["exposed_rows"] != 320
            or d["training_selection"]["family_counts"] != [4]*4 or d["actual_sigma"] != .15
            or (effect == CROSS and d["curved_teacher"]["gate_channel"] != 2)
            or d["curved_teacher"]["effect"] != effect
            or not .975 < d["train_norm"]["actual"]/d["train_norm"]["reference"] < 1.025):
        raise ValueError("Profile, zero gain or teacher differs at " + str(path))
    bundle = path.with_suffix(".weights")
    with safe_open(bundle/"raw.safetensors",framework="pt",device="cpu") as weights:
        keys = sorted(k for k in weights.keys() if k.startswith("neutral_field."))
        wanted = [] if arm == BASE else ["neutral_field.bias", "neutral_field.feature_weight", "neutral_field.weight"]
        if keys != wanted:
            raise ValueError("Incorrect RAW readout" + str(keys))
        norms = {k:float(weights.get_tensor(k).norm()) for k in keys}
        if any(not torch.isfinite(torch.tensor(v)) or v <= 0 for v in norms.values()):
            raise ValueError("A readout parameter failed to update from zero")
    unit = d["unit"]
    return dict(nominal=unit["score"], calibrated=d["score"], half_effect=unit["half_inside"],
                full_effect=unit["full_inside"], half_integrity=unit["half_match"], full_integrity=unit["full_match"],
                selected_gain=d["selected"]["strength"], seconds=d["seconds"], exact_off=d["off_bit_exact"],
                shared_G=check["common_G"], critic_buffers=check["critic"], extra_parameters=check["extra_parameters"],
                fresh_field=check["fresh_native_field"], trained_head_norms=norms, projections=check["projection_names"],
                **{k:row[k] for k in ("teacher","inputs","model","data","raw","receipt","critic_parameters")})


def outcome(root, pilot):
    groups,out = {},{}
    for row in rows(pilot):
        seed,family,effect,arm,_ = row
        groups.setdefault((seed,family,effect),{})[arm] = verify(root,row)
    for key, group in groups.items():
        good = [arm for arm in group.values() if "nominal" in arm]
        if pilot and len(good) != 3:
            raise ValueError("A disposable pilot diverged")
        for field in ("teacher","inputs","model","data","shared_G","fresh_field","critic_buffers","projections","critic_parameters"):
            if any(a[field] != good[0][field] for a in good[1:]):
                raise ValueError(f"Matched arms differ on {field} for {key}")
        out['/'.join(map(str,key))] = group
    save(root/("pilot-audit.json" if pilot else "evidence.json"),out)
    if pilot:return
    decision = {}
    for family in FAMILIES:
        cells = {}
        for effect in (MAG,CROSS):
            panel = [groups[(s,family,effect)] for s in SEEDS]
            if any("nominal" not in a for g in panel for a in g.values()):
                cells[effect] = dict(complete=False)
                continue
            means = {arm:{k:fmean(g[arm][k] for g in panel) for k in METRICS} for arm in ARMS}
            pairs = {}
            for control in (ODD,BASE):
                # Adapt the original shared contrast utility to this study's arm names.
                from even_neutral_study import EVEN as OLD_EVEN
                linked=[{OLD_EVEN:g[EVEN],control:g[control]} for g in panel]
                pairs[control]={k:contrast(linked,control,k) for k in METRICS}
            efficacy=all(p["nominal"]["mean"] >= 5 and p["nominal"]["wins"] == 3 for p in pairs.values())
            integrity=all(p[k]["mean"] >= -.02 for p in pairs.values() for k in ("half_integrity","full_integrity"))
            b=pairs[BASE]
            guard=(b["nominal"]["mean"]>=-2 and sum(x>=-2 for x in b["nominal"]["differences"])>=2
                   and min(b[k]["mean"] for k in ("half_integrity","full_integrity"))>=-.02)
            cells[effect]=dict(complete=True,means=means,contrasts=pairs,efficacy=efficacy,integrity=integrity,
                               full_efficacy_pass=efficacy and integrity,operator_guard=guard)
        decision[family]=cells
    overall=all(c[MAG].get("full_efficacy_pass",False) and c[CROSS].get("operator_guard",False)
                for c in decision.values())
    save(root/"decision.json", dict(families=decision,overall_pass=overall))


def main(root, scheduler, reservation):
    sys.path.insert(0,str(scheduler))
    from balanced_toy_admission import dispatch
    root.mkdir(parents=True,exist_ok=True)
    src = [HERE/x for x in ("CYCLE28_NATIVE_NEUTRAL.md","cycle28_native_neutral_study.py","effect_trials.py",
                            "located_score.py","portable_critic_screen.py","even_neutral_results.py")]
    src += [HERE.parents[1]/x for x in ("lumen_studio/particles.py","lumen_studio/shared_displacement.py",
                                        "lumen_studio_scoped/training.py","lumen_studio/comparison.py")]
    spec = {str(p.relative_to(HERE.parents[1])):sha256(p.read_bytes()).hexdigest() for p in src}
    dest=root/"registration.json"
    if dest.exists() and spec!=read(dest):raise ValueError("Registered source changed")
    save(dest,spec)
    def fit(idx_row):
        i,row=idx_row
        seed,family,effect,arm,steps=row
        path=path_for(root,row)
        if path.exists() or path.with_suffix(".diverged.json").exists(): return
        path.parent.mkdir(exist_ok=True,parents=True)
        cmd=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--backbone",family,"--seed",str(seed),"--fit-seed","1",
             "--effect",effect,"--recipe",arm,"--steps",str(steps),"--generator-rate-factor","1","--training-scenes",
             "16","--trajectory-schedule","studio10","--extended","--located","--output",str(path)]
        with path.with_suffix(".log").open("a") as log:
            dispatch(cmd, i%2, os.environ.copy(), log, reservation, root.parent/"gpu-admissions.jsonl")
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        for pilot in (True,False):
            if not (root/("pilot-audit.json" if pilot else "decision.json")).exists():
                with ThreadPoolExecutor(max_workers=10) as pool:
                    list(pool.map(fit,enumerate(rows(pilot))))
                outcome(root,pilot)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","scheduler","reservation"):p.add_argument(k,type=Path)
    a=p.parse_args()
    main(a.root,a.scheduler,a.reservation)

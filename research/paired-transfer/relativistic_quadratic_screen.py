"""Factor the clean conditioning field and the reference subtraction in the quadratic critic."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
import os
from pathlib import Path
from statistics import fmean
import sys

from safetensors import safe_open

from effect_trials import PAIR_SCALARS, SCALAR_GAIN
from generator_rate_screen import DEV, EFFECTS
from located_score import PROTOCOL
from located_screen import digest
from portable_critic_screen import check_pair, receipt
from reachability_screen import HERE, PRODUCT, launch_fit, read, save
from sixteen_teacher_screen import cache_index
from studio_trajectory_screen import checked_fit
from toy import COSMOS

TWO, FOUR = "scalar-2x", "scalar-4x"
CENTER, NEUTRAL, PAIR = PAIR_SCALARS
ARMS = (TWO, FOUR, CENTER, NEUTRAL, PAIR)
FRESH = (501113, 502229, 503339, 504443, 505559)


def checked(path, seed, effect, arm, times, steps=448):
    if arm in (TWO, FOUR):
        return checked_fit(path, seed, effect, arm, times, steps)
    row = receipt(path, seed, effect, arm, steps, generator_rate_factor=2)
    doc = read(path if "score" in row else path.with_suffix(".diverged.json"))
    if doc["trajectory_schedule"] != "studio10" or doc["backbone"] != COSMOS:
        raise ValueError("Wrong training trajectory or backbone")
    if "score" not in row:
        if doc["training_scenes"] != 16:
            raise ValueError("Diverged with different training exposure")
        return row
    geo = doc["geometry"]
    selection = doc["training_selection"]
    index = cache_index(path)
    if (doc["teacher_timesteps"] != times or index["selection"] != selection
            or len(index["shards"]) != 16 or any(s["count"] != 20 for s in index["shards"])
            or (selection["exposed_scenes"], selection["exposed_rows"], selection["family_counts"]) != (16,320,[4]*4)
            or row["model"] != dict(model=COSMOS,seed=seed,protocol="multi-effect-v1",trajectory_schedule="studio10")
            or geo["pair_trial"] != arm or (geo["quadratic_context"], geo["subtract_reference"]) != PAIR_SCALARS[arm]
            or geo["coordinate_mode"] != "edit-quadratic" or geo["spatial_mask"] is not False
            or geo["field_gain"] != "one-learned-scalar" or not geo["spectral_norm"]
            or not math.isclose(row["sigma"], geo["training_edit_rms"])):
        raise ValueError("Wrong native fit geometry, objective, noise or exposure")
    bundle = path.with_suffix(".weights")
    with safe_open(bundle/"critic.safetensors",framework="pt",device="cpu") as critic:
        if critic.metadata()["recipe"] != arm or int(critic.metadata()["steps"]) != steps:
            raise ValueError("Wrong serialized critic")
        for term in ("self_term", "cross_term"):
            if (critic.get_slice(term+".weight_orig").get_shape() != [8,8]
                    or any(critic.get_slice(term+"."+key).get_shape() != [8] for key in ("weight_u","weight_v"))):
                raise ValueError("Wrong normalized quadratic matrix")
        if PAIR_SCALARS[arm][0] == "neutral":
            rms = geo["training_neutral_rms"]
            if rms <= 0 or not math.isclose(float(critic.get_tensor("neutral_context_ratio")), row["sigma"]/rms, rel_tol=1e-6):
                raise ValueError("Neutral context scale differs")
        elif "neutral_context_ratio" in critic.keys() or geo["training_neutral_rms"] is not None:
            raise ValueError("Unexpected neutral-context scale")
    return dict(row,unit_score=doc["unit"]["score"],selected_dial=doc["selected"]["strength"])


def matched(rows):
    check_pair(rows)
    usable = [r for r in rows.values() if "score" in r]
    for row in usable:
        first, state = usable[0], row["initial_state"]
        initial = first["initial_state"]
        if (any(row[k] != first[k] for k in ("generator_parameters","critic_parameters","sigma","model","teacher","inputs","data"))
                or state["generator"] != initial["generator"] or state["spatial_mask"]
                or state.get("common_critic",state["critic"]) != initial.get("common_critic",initial["critic"])):
            raise ValueError("Unmatched training inputs, parameters or common initial buffers")


def pilot(sources, times):
    folder = sources/"cycle-relativistic-quadratic-pilot"
    original = checked_fit(sources/"cycle-studio-tenstep-pilot/studio10-scalar-2x.json",75131,"constant",TWO,times,1)
    rows = {arm:checked(folder/((SCALAR_GAIN if arm==TWO else arm)+".json"),75131,"constant",arm,times,1)
            for arm in (TWO,*PAIR_SCALARS)}
    matched(rows)
    if any(original[k] != rows[TWO][k] for k in ("raw","score","unit_score","teacher","inputs","initial_state")):
        raise ValueError("The original critic no longer reproduces the native one-step fit")
    return rows


def evidence(root, sources, stage, times):
    rows = {}
    for seed in DEV if stage=="development" else FRESH:
        effects = {}
        for effect in EFFECTS:
            cells = {}
            for arm in ARMS:
                directory = sources/"cycle-studio-tenstep" if stage=="development" and arm in (TWO,FOUR) else root
                cells[arm] = checked(directory/stage/effect/arm/f"{seed}.json",seed,effect,arm,times)
            matched(cells)
            effects[effect] = cells
        rows[str(seed)] = effects
    return rows


def report(rows):
    if any("score" not in row for effects in rows.values() for cells in effects.values() for row in cells.values()):
        return dict(complete=False,passes=False)
    scores = {}
    for arm in ARMS:
        seeds = {s:fmean(c[arm]["score"] for c in effects.values()) for s,effects in rows.items()}
        effects = {e:fmean(r[e][arm]["score"] for r in rows.values()) for e in EFFECTS}
        unit = fmean(c[arm]["unit_score"] for r in rows.values() for c in r.values())
        scores[arm] = dict(mean=fmean(seeds.values()),nominal=unit,seeds=seeds,effects=effects)
    ref = scores[PAIR]
    wins = {a:sum(v>scores[a]["seeds"][s] for s,v in ref["seeds"].items()) for a in (TWO,FOUR,NEUTRAL)}
    needed = 2 if len(rows)==3 else 4
    passes = (all(ref["mean"]>=scores[a]["mean"]+margin and wins[a]>=needed for a,margin in ((TWO,1),(FOUR,1),(NEUTRAL,.5)))
              and ref["nominal"]>=scores[TWO]["nominal"]-1
              and all(ref["effects"][e]>=scores[TWO]["effects"][e]-2 for e in EFFECTS))
    subtraction = {context:{e:scores[on]["effects"][e]-scores[off]["effects"][e] for e in EFFECTS}
                   for context,on,off in (("reference-edit",CENTER,TWO),("neutral",PAIR,NEUTRAL))}
    return dict(complete=True,scores=scores,wins=wins,subtraction_by_effect=subtraction,passes=passes)


def stage_fits(root, sources, stage, times):
    arms, seeds = (PAIR_SCALARS, DEV) if stage=="development" else (ARMS, FRESH)
    def fit(seed,effect,arm,gpu):
        path = root/stage/effect/arm/f"{seed}.json"
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.is_file() and not path.with_suffix(".diverged.json").is_file():
            cmd = [sys.executable,"-u",str(HERE/"effect_trials.py"),"--seed",str(seed),"--effect",effect,
                   "--recipe",SCALAR_GAIN if arm in (TWO,FOUR) else arm,"--steps","448","--training-scenes","16",
                   "--trajectory-schedule","studio10","--generator-rate-factor","4" if arm==FOUR else "2",
                   "--extended","--located","--output",str(path)]
            with path.with_suffix(".log").open("a") as log:
                launch_fit(cmd,gpu,dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),ANIMA_TOY_MAX_ACTIVE_FITS=str((3,7)[gpu])),log)
        checked(path,seed,effect,arm,times)
    futures = []
    with ThreadPoolExecutor(3) as zero, ThreadPoolExecutor(7) as one:
        for i,seed in enumerate(seeds):
            for j,effect in enumerate(EFFECTS):
                gpu = 0 if (i*3+j)%4==0 else 1
                futures.extend((zero,one)[gpu].submit(fit,seed,effect,arm,gpu) for arm in arms)
        for future in futures:
            future.result()
    rows = evidence(root,sources,stage,times)
    save(root/(stage+"-evidence.json"),rows)
    return report(rows)


def main(root, sources):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol = dict(metric=PROTOCOL,arms=list(ARMS),effects=list(EFFECTS),seeds=dict(development=list(DEV),confirmation=list(FRESH)),
            method="Cross clean neutral versus clean teacher-edit conditioning with reference-score subtraction versus direct scoring. Shared per-site quadratic encoder, two normalized matrices, identical learned parameters and common noise. The generator uses one shared caption displacement and one scalar field gain. All three changes use G 2x for 448 stock adversarial updates on 16 ten-step teacher pairs.",
            rule="Advance only the strict shared neutral-conditioned pair score. Require at least +1 calibrated point over each original rate, +0.5 over neutral without reference subtraction, and paired wins against each on 2/3 development and 4/5 fresh models. Nominal score must be within one point of original 2x or better and no effect may fall more than two points. The teacher-edit centered row is a mechanism control.",
            source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"effect_trials.py",HERE/"portable_critic_screen.py",
                    PRODUCT/"lumen_studio/edit_coordinate_critic.py",PRODUCT/"lumen_studio_scoped/training.py")})
        if (root/"protocol.json").exists() and read(root/"protocol.json")!=protocol:
            raise ValueError("Registered quadratic pair-form experiment changed")
        save(root/"protocol.json",protocol)
        times=read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        save(root/"pilot.json",pilot(sources,times))
        development=stage_fits(root,sources,"development",times)
        save(root/"screen.json",development)
        confirmation=stage_fits(root,sources,"confirmation",times) if development["passes"] else None
        save(root/"decision.json",dict(development=development,confirmation=confirmation,
                                        qualified=bool(confirmation and confirmation["passes"])))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("sources",type=Path)
    args=parser.parse_args()
    main(args.root,args.sources)

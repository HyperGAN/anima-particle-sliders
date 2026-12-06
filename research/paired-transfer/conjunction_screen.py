"""Fit matched additive, multiplicative and site-permuted masks on the unchanged transfer toy."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import fmean

from located_score import PROTOCOL
from located_screen import digest
from lumen_studio.coordinate_gate import CONJUNCTION, CONJUNCTION_PERMUTED
from reachability_screen import EFFECTS, HERE, PRODUCT, read, run_fits, save

BASE = "factor-linear"
ARMS = {a: (a, 1024) for a in (CONJUNCTION, BASE, CONJUNCTION_PERMUTED)}
DEV = (61103,61217,61331)
FRESH = (52001,52002,52003,52004,52005)


def phase(folder,seeds,effects):
    failures=run_fits(folder,list(ARMS),seeds,ARMS,located=True,workers=4,record_divergence=True,effects=effects)
    if failures:return {},failures
    result={}
    for arm in ARMS:
        per_seed={}
        for seed in seeds:
            rows={}
            for e in effects:
                path=folder/e/arm/f"{seed}.json"
                row=read(path);baseline=read(folder/e/BASE/f"{seed}.json")
                if (row["data_sha256"],row["train_norm"])!=(baseline["data_sha256"],baseline["train_norm"]):
                    raise ValueError("Data and physical scale must match across arms")
                if (row["protocol"],row["actual_sigma"],row["coordinate_gate"]["batch"],
                    row["coordinate_gate"]["row_exposures"],row["schedule_horizon"])!=(PROTOCOL,.03,8,8192,1024):
                    raise ValueError("Unexpected training method, exposure or schedule")
                if any(digest(path.with_suffix(".weights")/n)!=h for n,h in row["archive"].items()):
                    raise ValueError("Archived generator differs")
                rows[e]=row
            scores={e:q["score"] for e,q in rows.items()};q=rows["quadrant"]
            per_seed[seed]=dict(score=fmean(scores.values()),effects=scores,spill=q["selected"]["full_spill"],
                inside=q["diagnostics"]["selected"]["output_energy_in_region"],mask_swap=q["mask_swap"]["drop"])
        result[arm]=dict(score=fmean(r["score"] for r in per_seed.values()),seeds=per_seed,
                         effects={e:fmean(r["effects"][e] for r in per_seed.values()) for e in effects})
    return result,{}


def main(folder,shams,precursor):
    lock=(folder/"run.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    receipt=read(folder/"neon/receipt.json")
    if receipt["reported_model"]!="google/gemini-4-neon" or digest(folder/"neon/answer.md")!=receipt["answer_sha256"]:
        raise ValueError("Neon receipt differs")
    for name in ("toy.py","located_score.py","located_shams.py"):
        if digest(HERE/name)!=read(shams)["source"][name]:raise ValueError("Sealed benchmark differs")
    files=[Path(__file__),*(HERE/n for n in ("effect_trials.py","reachability_screen.py","toy.py","located_score.py",
           "located_archive.py","shared_displacement_probe.py")),*(PRODUCT/n for n in ("lumen_studio/coordinate_gate.py",
           "lumen_studio/particles.py","lumen_studio_scoped/training.py"))]
    spec=dict(primary=PROTOCOL,arms=ARMS,effects=EFFECTS,phase_effects=dict(screen=["quadrant"],confirmation=EFFECTS),
        dev=DEV,fresh=FRESH,neon=receipt["answer_sha256"],shams=digest(shams),
        discovery={s:digest(precursor/f"replay-{s}.json") for s in (46301,46411)},
        seed_selection="Neon's suggested development seeds 51001 and 51002 were already running in the 3000-update study. "
        "Replaced the development set with 61103,61217,61331 before fitting; confirmed all three and the five fresh seeds were unused.",
        selection="At terminal step 1024, every development backbone must improve the quadrant by >=15 relative to both "
        "the additive and fixed-permutation control, with full spill <=.15 and in-region output energy >=.80. "
        "Five disjoint backbones over three effects must average >=95 and beat each control on >=4/5 paired seed means.",
        source={str(p.relative_to(PRODUCT)):digest(p) for p in files})
    path=folder/"protocol.json"
    if path.exists() and read(path)!=json.loads(json.dumps(spec)):raise ValueError("Conjunction study changed")
    save(path,spec)
    if (folder/"decision.json").exists():return
    rows,failures=phase(folder,DEV,("quadrant",))
    if failures:
        save(folder/"decision.json",dict(divergences=failures,solved=False,promoted=None));return
    criteria={}
    for seed in DEV:
        v=rows[CONJUNCTION]["seeds"][seed]
        criteria[seed]=dict(inside=v["inside"]>=.80,spill=v["spill"]<=.15,
            additive=v["score"]-rows[BASE]["seeds"][seed]["score"]>=15,
            permuted=v["score"]-rows[CONJUNCTION_PERMUTED]["seeds"][seed]["score"]>=15)
    eligible=all(all(r.values()) for r in criteria.values())
    result=dict(screen=rows,eligible=eligible,criteria=criteria,solved=False,promoted=None)
    save(folder/"screen.json",result)
    if eligible:
        fresh,failures=phase(folder/"confirmation",FRESH,EFFECTS)
        if failures:result["confirmation_divergences"]=failures
        else:
            wins={a:sum(fresh[CONJUNCTION]["seeds"][s]["score"]>fresh[a]["seeds"][s]["score"] for s in FRESH)
                  for a in (BASE,CONJUNCTION_PERMUTED)}
            solved=fresh[CONJUNCTION]["score"]>=95 and min(wins.values())>=4
            result.update(confirmation=fresh,wins=wins,solved=solved,promoted=CONJUNCTION if solved else None)
    save(folder/"decision.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","shams","precursor"):p.add_argument(name,type=Path)
    a=p.parse_args();main(a.folder.resolve(),a.shams.resolve(),a.precursor.resolve())

"""Separate selection of neutral caption coordinates for native spatial placement and gain."""
import argparse
import fcntl
import json
from pathlib import Path

from coordinate_gate_screen import DivergedFits, phase
from located_score import PROTOCOL
from located_screen import digest
from lumen_studio.coordinate_gate import SEPARATE_MIX, SHARED_MIX, SEPARATE_DONOR, SIMPLEX_MIX
from reachability_screen import EFFECTS, HERE, PRODUCT, read, save

ARMS={a:(a,448) for a in (SEPARATE_MIX,SHARED_MIX,SEPARATE_DONOR,SIMPLEX_MIX)}
DEV=(66103,66221)
FRESH=(67103,67213,67339,67447,67559)


def main(folder,shams,previous):
    lock=(folder/"run.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    receipt=read(folder/"neon/receipt.json")
    if receipt["reported_model"]!="google/gemini-4-neon" or digest(folder/"neon/answer.md")!=receipt["answer_sha256"]:
        raise ValueError("Unverified Neon recommendation")
    for n in ("toy.py","located_score.py","located_shams.py"):
        if digest(HERE/n)!=read(shams)["source"][n]:raise ValueError("The sealed toy protocol changed")
    files=[Path(__file__),*(HERE/n for n in ("effect_trials.py","coordinate_gate_screen.py","reachability_screen.py",
           "toy.py","located_score.py","located_archive.py","shared_displacement_probe.py")),*(PRODUCT/n for n in
           ("lumen_studio/coordinate_gate.py","lumen_studio_scoped/training.py","lumen_studio/particles.py"))]
    spec=dict(primary=PROTOCOL,dev=DEV,fresh=FRESH,effects=EFFECTS,arms=ARMS,neon=receipt["answer_sha256"],
        shams=digest(shams),previous=digest(previous/"decision.json"),
        selection="On each dev seed require >=65 mean, quadrant >=45 and context >=60, >=.70 quadrant energy and "
        ">=15 mask-reassignment drop. Quadrant >=10 over shared-importance model and >=20 over donor. Context >=15 over donor. "
        "Report the previous signed simplex-mix as an additional matched incumbent. Five fresh seeds must average >=95 "
        "and win >=4/5 against each of shared, donor and the incumbent.",
        source={str(p.relative_to(PRODUCT)):digest(p) for p in files})
    dest=folder/"protocol.json"
    if dest.exists() and read(dest)!=json.loads(json.dumps(spec)):raise ValueError("Independent spatial gain design changed")
    save(dest,spec)
    if (folder/"decision.json").exists():return
    try:
        dev=phase(folder,DEV,ARMS,SIMPLEX_MIX,record_divergence=True)
    except DivergedFits as failure:
        save(folder/"decision.json",dict(divergences=failure.args[0],solved=False,promoted=None));return
    checks={}
    for s in DEV:
        v={a:dev[a]["seeds"][s] for a in ARMS};n=v[SEPARATE_MIX];q=n["effects"]["quadrant"];c=n["effects"]["context"]
        checks[s]=dict(mean=n["score"]>=65,quadrant=q>=45,context=c>=60,inside=n["inside"]>=.70,
            swap=n["mask_swap_drop"]>=15,shared=q-v[SHARED_MIX]["effects"]["quadrant"]>=10,
            donor=q-v[SEPARATE_DONOR]["effects"]["quadrant"]>=20,context_donor=c-v[SEPARATE_DONOR]["effects"]["context"]>=15)
    eligible=all(all(r.values()) for r in checks.values())
    result=dict(screen=dev,criteria=checks,eligible=eligible,promoted=None,solved=False)
    save(folder/"screen.json",result)
    if eligible:
        try:
            fresh=phase(folder/"confirmation",FRESH,ARMS,SIMPLEX_MIX,record_divergence=True)
        except DivergedFits as failure:
            result["confirmation_divergences"]=failure.args[0]
        else:
            wins={a:sum(fresh[SEPARATE_MIX]["seeds"][s]["score"]>fresh[a]["seeds"][s]["score"] for s in FRESH)
                  for a in (SHARED_MIX,SEPARATE_DONOR,SIMPLEX_MIX)}
            solved=fresh[SEPARATE_MIX]["score"]>=95 and min(wins.values())>=4
            result.update(confirmation=fresh,wins=wins,solved=solved,promoted=SEPARATE_MIX if solved else None)
    save(folder/"decision.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("folder","shams","previous"):p.add_argument(n,type=Path)
    a=p.parse_args();main(a.folder.resolve(),a.shams.resolve(),a.previous.resolve())

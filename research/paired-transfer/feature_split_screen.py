"""Test the independent contributions of signed and squared captions to spatial and gain heads."""
import argparse
import fcntl
from pathlib import Path

from coordinate_gate_screen import DivergedFits, DENSE, LINEAR, CANDIDATE as QUAD, phase
from lumen_studio.coordinate_gate import SPLIT, REVERSE, SPLIT_DONOR, LINEAR_DONOR
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS,HERE,PRODUCT,read,save

DEV=(47101,47201)
FRESH=(55109,55213,55331,55441,55547)
ARMS={a:(a,448) for a in (SPLIT,LINEAR,QUAD,REVERSE,SPLIT_DONOR)}


def select(rows):
    def conditions(seed):
        r={a:rows[a]["seeds"][seed] for a in ARMS}
        def effect(arm,e):return r[arm]["effects"][e]
        q=lambda a:effect(a,"quadrant")
        context=lambda a:effect(a,"context")
        return dict(replication=q(LINEAR)-q(QUAD)>=5,
            split_local=abs(q(SPLIT)-q(LINEAR))<=2 and q(SPLIT)-q(QUAD)>=8 and
                        r[SPLIT]["inside"]>=.4 and r[SPLIT]["mask_swap_drop"]>=8,
            split_donor=q(SPLIT)-q(SPLIT_DONOR)>=15 and context(SPLIT)-context(SPLIT_DONOR)>=10,
            stable_constant=abs(effect(SPLIT,"constant")-effect(QUAD,"constant"))<=2,
            gain=context(SPLIT)-context(LINEAR)>=5)
    checks={s:conditions(s) for s in DEV}
    if all(all(v.values()) for v in checks.values()):
        winner=SPLIT
    elif all(v["replication"] and not v["gain"] for v in checks.values()):
        winner=LINEAR
    else:
        return None,checks
    ready=all(rows[winner]["seeds"][s]["score"]>=80 and
              rows[winner]["seeds"][s]["effects"]["quadrant"]>=70 and
              rows[winner]["seeds"][s]["inside"]>=.70 for s in DEV)
    return winner if ready else None,checks


def main(folder,shams,precursor):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/"run.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    receipt=read(folder/"neon/receipt.json")
    assert receipt["reported_model"]=="google/gemini-4-neon" and digest(folder/"neon/answer.md")==receipt["answer_sha256"]
    for n in ("toy.py","located_score.py","located_shams.py"):
        assert digest(HERE/n)==read(shams)["source"][n]
    files=[Path(__file__),HERE/"effect_trials.py",HERE/"coordinate_gate_screen.py",HERE/"located_score.py",HERE/"toy.py",
           HERE/"reachability_screen.py",HERE/"located_archive.py",PRODUCT/"lumen_studio/coordinate_gate.py",
           PRODUCT/"lumen_studio_scoped/training.py",PRODUCT/"lumen_studio/particles.py"]
    discovery={a:digest(precursor/"quadrant"/a/"46301.json") for a in (QUAD,LINEAR)}
    spec=dict(primary=PROTOCOL,dev=list(DEV),fresh=list(FRESH),arms={k:list(v) for k,v in ARMS.items()},effects=list(EFFECTS),
              discovery=discovery,neon=receipt["answer_sha256"],shams=digest(shams),
              selection="Independent two-seed 2 by 2 factorial with split-feature donor. Reproduce the linear quadrant advantage on both backbones. Separate amplitude and location gates; fresh mean >=95 and >=4/5 wins over both dense and matched donor.",
              source={str(p.resolve().relative_to(PRODUCT)):digest(p) for p in files})
    proto=folder/"protocol.json"
    if proto.exists() and read(proto)!=spec:raise ValueError("Feature-split protocol differs")
    save(proto,spec)
    if (folder/"decision.json").exists():return
    try:
        dev=phase(folder,DEV,ARMS,SPLIT,record_divergence=True)
    except DivergedFits as error:
        save(folder/"decision.json",dict(divergences=error.args[0],solved=False,promoted=None));return
    winner,checks=select(dev)
    decision=dict(screen=dev,criteria=checks,eligible=winner,solved=False,promoted=None)
    save(folder/"screen.json",decision)
    if winner:
        donor=SPLIT_DONOR if winner==SPLIT else LINEAR_DONOR
        arms={a:(a,448) for a in (winner,DENSE,donor)}
        try:
            fresh=phase(folder/"confirmation",FRESH,arms,winner,record_divergence=True)
        except DivergedFits as error:
            decision["confirmation_divergences"]=error.args[0]
            save(folder/"decision.json",decision);return
        wins={a:sum(fresh[winner]["seeds"][s]["score"]>fresh[a]["seeds"][s]["score"] for s in FRESH) for a in (DENSE,donor)}
        solved=fresh[winner]["score"]>=95 and min(wins.values())>=4
        decision.update(confirmation=fresh,wins=wins,solved=solved,promoted=winner if solved else None)
    save(folder/"decision.json",decision)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("folder","shams","precursor"):p.add_argument(arg,type=Path)
    a=p.parse_args();main(a.folder.resolve(),a.shams.resolve(),a.precursor.resolve())

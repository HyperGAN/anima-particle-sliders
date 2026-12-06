"""Test whether omitting ongoing normalization preserves the measured transition score."""
import argparse
import fcntl
from pathlib import Path
from statistics import fmean
import time

from scalar_critic_normalization import EFFECTS,FRESH,digest,phase,read,save

MARGIN=1.


def assess(rows):
    def delta(cell):
        if any("score" not in r for r in cell.values()):
            return None
        return cell["initial_only"]["score"]-cell["stock"]["score"]
    differences={s:{e:delta(c) for e,c in tasks.items()} for s,tasks in rows.items()}
    if set(differences)!={str(s) for s in FRESH} or any(set(t)!=set(EFFECTS) for t in differences.values()):
        raise ValueError("Incomplete normalization comparison")
    complete=all(x is not None for seed in differences.values() for x in seed.values())
    seed_means={s:fmean(t.values()) for s,t in differences.items()} if complete else {}
    effects={e:fmean(t[e] for t in differences.values()) for e in EFFECTS} if complete else {}
    return dict(differences=differences,by_seed=seed_means,by_effect=effects,
                mean=fmean(seed_means.values()) if complete else None,
                within_margin=complete and min(seed_means.values())>-MARGIN and min(effects.values())>-MARGIN)


def main(root,previous):
    with (root/"tolerance.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=dict(parent_protocol_sha256=digest(root/"protocol.json"),seeds=list(FRESH),effects=list(EFFECTS),margin_points=MARGIN,
                      reasoning="One point is 1% of the transition-score scale and less than a tenth of the observed 11.07-point advantage of the 2x caption recipe over the shipped baseline.",
                      selection="Run every fresh cell regardless of the development rank. To call the plain critic adequate on these backbones, its overall loss must be less than one point on each backbone, and its average loss on each effect must be less than one point. Any divergence fails the adequacy check.",
                      interpretation="This variation tests whether a full-time norm is dispensable within a stated tolerance. The original separate test for higher scores remains unchanged.")
        path=root/"tolerance-protocol.json"
        if path.exists():
            if read(path)!=protocol:
                raise ValueError("Normalization tolerance protocol changed")
        elif (root/"confirmation").exists() or (root/"decision.json").exists():
            raise ValueError("The paired confirmation protocol must precede its results")
        save(path,protocol)
        while not (root/"decision.json").exists():
            time.sleep(20)
        if read(root/"decision.json")["confirmation"] is None:
            phase(root/"confirmation",previous/"confirmation",FRESH)
        verdict=assess(read(root/"confirmation/evidence.json"))
        save(root/"tolerance-decision.json",verdict)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("previous",type=Path)
    args=parser.parse_args()
    main(args.output,args.previous)

"""Resolve the scalar rate tradeoff on nine untouched backbones at three fixed rates."""
import argparse
import fcntl
from pathlib import Path
from statistics import fmean

from generator_rate_screen import DEV, EFFECTS, FRESH, matched, phase, record, summarize
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE, read, save

NEW = (89119,89333,89531,89707,89917,90127,90313,90529,90709)
ARMS = ("scalar-2x","scalar-3x","scalar-4x")


def directions(study, finalists):
    seen = {}
    for seed in FRESH:
        scores = {}
        for arm,folder in (("scalar-2x",study/"confirmation"),("scalar-4x",finalists)):
            paths = [folder/e/arm/f"{seed}.json" for e in EFFECTS]
            if all(p.is_file() for p in paths):
                scores[arm] = fmean(record(p,seed,e,arm,448)["score"] for p,e in zip(paths,EFFECTS,strict=True))
        if len(scores)==2:
            seen[str(seed)]=scores["scalar-2x"]-scores["scalar-4x"]
    if sum(x>0 for x in seen.values())<2 or sum(x<0 for x in seen.values())<2:
        raise ValueError("The original five-seed rate comparison still permits four wins by one rate")
    return seen


def dev_evidence(root, original):
    rows={}
    for seed in DEV:
        rows[str(seed)]={}
        for effect in EFFECTS:
            cell={}
            for a in ARMS:
                folder=root/"development" if a=="scalar-3x" else original/"448"
                cell[a]=record(folder/effect/a/f"{seed}.json",seed,effect,a,448)
            matched(cell)
            rows[str(seed)][effect]=cell
    return rows,summarize(rows,ARMS)


def compare(summary):
    comparisons={}
    winners=[]
    for a in ARMS:
        strong=True
        for b in ARMS:
            if a==b:
                continue
            diffs={s:None if None in (r[a],r[b]) else r[a]-r[b] for s,r in summary["by_seed"].items()}
            complete=None not in diffs.values()
            mean=fmean(diffs.values()) if complete else None
            wins=sum(v>0 for v in diffs.values() if v is not None)
            comparisons[a+" / "+b]=dict(by_seed=diffs,mean=mean,wins=wins)
            strong = strong and complete and mean>0 and wins>=7
        if strong:winners.append(a)
    return dict(scores=summary,paired=comparisons,supported=winners)


def main(root,original,finalists):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=root/"protocol.json"
        at_registration=read(path)["earlier_differences_at_registration"] if path.is_file() else directions(original,finalists)
        protocol=dict(metric=PROTOCOL,development=list(DEV),independent=list(NEW),rates=list(ARMS),effects=list(EFFECTS),
                      updates=448,batch=2,horizon=1024,earlier_differences_at_registration=at_registration,
                      question="Does an intermediate generator rate resolve the effect tradeoff?",
                      selection="Run all three rates regardless of development scores. A higher mean and at least seven "
                                "of nine paired backbone wins over each other rate support a relative preference. "
                                "Otherwise report the measured ranking and its uncertainty. The earlier five seeds remain separate.",
                      settings="Generator 0.0015, 0.00225 or 0.003. Critic 0.009 and particle prior 0.03 in all fits.",
                      source={p.name:digest(p) for p in (Path(__file__),HERE/"effect_trials.py",HERE/"generator_rate_screen.py",
                                                          HERE/"portable_critic_screen.py",HERE/"located_score.py")})
        if path.exists() and read(path)!=protocol:
            raise ValueError("The registered independent comparison changed")
        save(path,protocol)
        if (root/"decision.json").is_file():return
        phase(root/"development",DEV,("scalar-3x",),448,{})
        rows,scores=dev_evidence(root,original)
        save(root/"development-evidence.json",rows)
        save(root/"development-scores.json",scores)
        rows,scores=phase(root/"independent",NEW,ARMS,448,{})
        save(root/"independent-evidence.json",rows)
        save(root/"decision.json",compare(scores))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","original","finalists"):parser.add_argument(name,type=Path)
    args=parser.parse_args()
    main(args.root.resolve(),args.original.resolve(),args.finalists.resolve())

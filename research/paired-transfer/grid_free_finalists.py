"""Compare both development finalists on the same five fresh backbones."""
import argparse
import fcntl
from pathlib import Path
import time

from generator_rate_screen import ARMS, BASE, EFFECTS, FRESH, FULL, beats, matched, phase, record, summarize
from located_screen import digest
from reachability_screen import HERE, read, save


def main(root, study):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        screen = read(study / "screen.json")
        if sorted(screen["eligible"]) != ["scalar-2x", "scalar-4x"]:
            raise ValueError("Expected both rates to have beaten the development controls")
        spec = dict(metric="located-effect-transition-v2", steps=448, seeds=FRESH, effects=EFFECTS,
                    development_sha256=digest(study/"screen.json"), primary_selection="scalar-2x",
                    question="Did the development winner also rank above the other eligible rate on fresh backbones?",
                    comparison="Report all five seed differences, the mean across three effects, and the number of paired wins. "
                               "Four of five wins and a higher mean over the other rate support a preference. "
                               "Otherwise report uncertainty between rates. The original five-backbone qualification remains separate.",
                    source={f.name:digest(f) for f in (Path(__file__),HERE/"generator_rate_screen.py",HERE/"effect_trials.py")})
        if (root/"protocol.json").exists() and read(root/"protocol.json") != {**spec,"seeds":list(FRESH),"effects":list(EFFECTS)}:
            raise ValueError("Registered finalist study changed")
        save(root/"protocol.json",spec)
        if (root/"decision.json").exists():
            return
        phase(root,FRESH,("scalar-4x",),448,{})
        rows={}
        for seed in FRESH:
            rows[str(seed)]={}
            for effect in EFFECTS:
                cell={}
                for arm in ARMS:
                    folder=root if arm=="scalar-4x" else study/"confirmation"
                    path=folder/effect/arm/f"{seed}.json"
                    while not (path.exists() or path.with_suffix(".diverged.json").exists()):
                        time.sleep(15)
                    cell[arm]=record(path,seed,effect,arm,448)
                matched(cell)
                rows[str(seed)][effect]=cell
        scores=summarize(rows,ARMS)
        differences={}
        for seed,cell in scores["by_seed"].items():
            a,b=cell["scalar-2x"],cell["scalar-4x"]
            differences[seed]=None if a is None or b is None else a-b
        best=None
        if None not in differences.values():
            for arm,sign in (("scalar-2x",1),("scalar-4x",-1)):
                if (sum(sign*d for d in differences.values())>0 and
                        sum(sign*d>0 for d in differences.values())>=4 and beats(scores,arm,4)):
                    best=arm
        save(root/"evidence.json",rows)
        save(root/"decision.json",dict(summary=scores,paired_2x_minus_4x=differences,
                                       supported_rate=best,original_selection="scalar-2x"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("study",type=Path)
    args=parser.parse_args()
    main(args.output.resolve(),args.study.resolve())

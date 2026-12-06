"""Compare the chosen grid-free architecture and shipped base on unseen conditional U-Nets."""
import argparse
import fcntl
from pathlib import Path
from statistics import fmean

from generator_rate_screen import BASE,EFFECTS,phase
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE,PRODUCT,read,save
from toy import UNET

SEEDS=(91129,91303,91513,91703,91909)
ARMS=(BASE,"scalar-2x","scalar-4x")


def compare(scores):
    comparisons={}
    for a in ARMS:
        for b in ARMS:
            if a==b:
                continue
            rows=[None if None in (r[a],r[b]) else r[a]-r[b] for r in scores["by_seed"].values()]
            mean=fmean(rows) if None not in rows else None
            wins=sum(v>0 for v in rows if v is not None)
            comparisons[a+" / "+b]=dict(by_seed=dict(zip(scores["by_seed"],rows)),mean=mean,wins=wins,
                                         supported=mean is not None and mean>0 and wins>=4)
    return dict(scores=scores,pairs=comparisons,leaders=[a for a in ARMS if
                all(comparisons[a+" / "+b]["supported"] for b in ARMS if a!=b)])


def main(root):
    root.mkdir(exist_ok=True,parents=True)
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        files=[HERE/n for n in ("unet_rate_confirmation.py","effect_trials.py","toy.py","located_archive.py",
                                "located_score.py","generator_rate_screen.py","portable_critic_screen.py")]
        files.extend((PRODUCT/"lumen_studio/particles.py",PRODUCT/"lumen_studio_scoped/training.py"))
        spec=dict(backbone=UNET,metric=PROTOCOL,seeds=list(SEEDS),effects=list(EFFECTS),arms=list(ARMS),
                  updates=448,horizon=1024,batch_size=2,
                  question="Does the scalar overall-score contender beat the paired projection base on five previously unfitted frozen U-Nets, and does the preference between its rates repeat?",
                  rule="Compare higher means and at least four of five matched backbone wins for each pair. A unique leader must satisfy that criterion against both other recipes. Report calibrated and nominal-dose scores separately.",
                  source={str(f.relative_to(PRODUCT)):digest(f) for f in files})
        protocol=root/"protocol.json"
        if protocol.exists() and read(protocol)!=spec:
            raise ValueError("U-Net confirmation changed after registration")
        save(protocol,spec)
        rows,scores=phase(root,SEEDS,ARMS,448,{},backbone=UNET,workers=8,separate_cards=True)
        save(root/"evidence.json",rows)
        save(root/"decision.json",compare(scores))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)

"""Choose the stock generator rate using only paired neutral and target training fields."""
import argparse
import fcntl
from pathlib import Path
from statistics import fmean
import tempfile
import time

import torch
from effect_trials import Scenes, train_scale
from generator_rate_screen import EFFECTS, matched, record, summarize
from located_screen import digest
from reachability_screen import read, save
from scalar_rate_resolution import ARMS, NEW
from toy import runtime, training_cache

ADAPTIVE="training-support"
EXPECTED_PROTOCOL="e56804b0c4dce4f5c39ee021ab977502cee23bb47c7b3ab0dc0167ef768e336c"


def support(field):
    if field.ndim<3 or field.shape[0]!=1 or not torch.isfinite(field).all():
        raise ValueError("Expected a finite, single, channel-first response field")
    energy=field.double().square().sum(1).flatten()
    norm=energy.square().sum().item()
    return energy.sum().item()**2/(energy.numel()*norm) if norm>0 else None


def select_rate(cache):
    if cache.index["identity"]["split"]!="train":
        raise ValueError("Rate selection requires the native training split")
    ratios=[]
    for i in range(len(cache)):
        row=cache[i]
        neutral,positive=row["neutral"],row["positive"]
        if neutral.shape!=positive.shape:
            raise ValueError("Neutral and target fields differ in shape")
        base=support(neutral)
        edit=support(positive.double()-neutral.double())
        if base is not None and edit is not None:
            ratios.append(edit/base)
    if not ratios:
        raise ValueError("No informative paired training fields")
    relative=fmean(ratios)
    return dict(factor=2 if relative<.5 else 4,relative_support=relative,
                measured=len(ratios),total=len(cache),threshold=.5)


@torch.inference_mode()
def before_fit(seed,effect,device):
    rt=runtime(seed,device)
    rt.identity=dict(rt.identity,protocol="multi-effect-v1")
    try:
        train=Scenes.make(seed+10000,64,rt.device,effect)
        scale,_,_=train_scale(rt,train,effect)
        with tempfile.TemporaryDirectory() as tmp:
            cache,_,_=training_cache(Path(tmp)/"teachers",rt,seed+10000,teacher_id=effect,
                    scene_batch=(train.x,train.tokens,train.tokens+train.shift,train.group),
                    teacher_field=train.predictor(rt,1.,scale))
            return dict(**select_rate(cache),model=rt.identity,teacher=cache.index["fingerprint"],
                        inputs=cache.index["input_fingerprint"])
    finally:
        rt.mixer.close()


def choose_row(prediction,cells):
    for row in cells.values():
        if "score" in row and any(row[k]!=prediction[k] for k in ("model","inputs","teacher")):
            raise ValueError("Selection and independently fitted endpoint used different training fields")
    return cells[f"scalar-{prediction['factor']}x"]


def results(rows):
    scores=summarize(rows,(ADAPTIVE,*ARMS))
    pairs={}
    for arm in ARMS:
        differences={s:None if None in (v[ADAPTIVE],v[arm]) else v[ADAPTIVE]-v[arm]
                     for s,v in scores["by_seed"].items()}
        vals=list(differences.values())
        avg=fmean(vals) if None not in vals else None
        wins=sum(v>0 for v in vals if v is not None)
        pairs[arm]=dict(by_seed=differences,mean=avg,wins=wins,supported=avg is not None and avg>0 and wins>=7)
    return dict(scores=scores,pairs=pairs,supported=all(row["supported"] for row in pairs.values()))


def main(root,fixed,device):
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if digest(root/"protocol.json")!=EXPECTED_PROTOCOL or read(root/"protocol.json")["independent"]!=list(NEW):
            raise ValueError("Training-only rule or test seeds differ from the registration")
        path=root/"assignments.json"
        if not path.is_file():
            assignments={str(s):{e:before_fit(s,e,device) for e in EFFECTS} for s in NEW}
            save(path,assignments)
        assignments=read(path)
        while not (fixed/"decision.json").is_file():
            time.sleep(30)
        rows={}
        for s in NEW:
            rows[str(s)]={}
            for e in EFFECTS:
                cells={a:record(fixed/"independent"/e/a/f"{s}.json",s,e,a,448) for a in ARMS}
                matched(cells)
                cells[ADAPTIVE]=choose_row(assignments[str(s)][e],cells)
                rows[str(s)][e]=cells
        save(root/"evidence.json",rows)
        save(root/"decision.json",results(rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("fixed",type=Path)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    main(args.root,args.fixed,args.device)

"""Train matched native generator and shuffle controls after a verified live gradient intervention."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from statistics import fmean
import sys
import time

from located_screen import digest
from located_score import PROTOCOL
from reachability_screen import EFFECTS,HERE,PRODUCT,launch_fit,read,save
from response_units import BASE,LARGE,LARGE_NULL,PLAIN_NULL

DEV=(41009,41017)
FRESH=(52103,52223,52321,52433,52541)
ARMS=(LARGE,LARGE_NULL,PLAIN_NULL,BASE)


def train(root, sibling, seeds, effects, *, reuse):
    jobs=[(s,e,a) for e in effects for s in seeds for a in ARMS if not (reuse and a==BASE)]
    def worker(slot):
        gpu=slot%2
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
        for seed,effect,arm in jobs[slot::4]:
            dest=root/effect/arm/f"{seed}.json"
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists() and not dest.with_suffix(".diverged.json").exists():
                with dest.with_suffix(".log").open("a") as log:
                    launch_fit([sys.executable,"-u",str(HERE/"effect_trials.py"),"--effect",effect,"--recipe",arm,
                                "--seed",str(seed),"--steps","448","--extended","--located","--output",str(dest)],gpu,env,log)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker,range(4)))
    data={a:{} for a in ARMS}
    for effect in effects:
        for seed in seeds:
            batch={}
            for arm in ARMS:
                dest=(sibling if reuse and arm==BASE else root)/effect/arm/f"{seed}.json"
                while not dest.exists():
                    if dest.with_suffix(".diverged.json").exists():
                        return {},dict(arm=arm,effect=effect,seed=seed,record=read(dest.with_suffix(".diverged.json")))
                    time.sleep(15)
                row=read(dest);units=row["response_units"]
                assert (row["seed"],row["effect"],row["recipe"],row["steps"],row["protocol"],row["training_method"])==(seed,effect,arm,448,PROTOCOL,"stock-unified_v17")
                assert units["physical_noise"]==.15 and units["response_scale"]==(10. if arm in (LARGE,LARGE_NULL) else 1.)
                assert units["critic"]==("permuted-quadratic" if arm in (LARGE_NULL,PLAIN_NULL) else "edit-quadratic")
                assert all(digest(dest.with_suffix(".weights")/name)==v for name,v in row["archive"].items())
                raw=read(dest.with_suffix(".weights")/"raw.engine.json");assert raw["completed_steps"]==448 and raw["weights"]=="live"
                ratios={}
                if arm in (LARGE,LARGE_NULL):
                    ratios={v["tick"]:v["field"]["logit_over_total"] for v in row["loss_paths"]}
                    assert set(ratios)=={1,64,224,448}
                batch[arm]=row["data_sha256"]
                data[arm].setdefault(seed,{})[effect]=dict(score=row["score"],ratios=ratios,
                    in_region=row["diagnostics"]["selected"]["output_energy_in_region"],receipt=digest(dest),archive=row["archive"])
            assert len(set(batch.values()))==1
    return data,None


def main(folder, gate, sibling):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/"run.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert read(gate/"gate.json")["passed"]
    spec=dict(primary=PROTOCOL,dev=list(DEV),fresh=list(FRESH),arms=list(ARMS),gate=digest(gate/"gate.json"),
              neon=digest(gate/"neon/answer.md"),parent=digest(sibling/"protocol.json"),
              correction="The sibling has an exact rs=1 aligned baseline; run the missing rs=1 high-noise shuffle as a new control. Both high-unit arms are fresh.",
              selection="Both development seeds: quadrant >=5 over matched shuffle, above plain units, and logit/total >=.5 at 64,224,448. Then fresh five-seed mean >=95 with >=4 wins over both primary controls.",
              source={p.name:digest(p) for p in (Path(__file__),HERE/"response_units.py",HERE/"effect_trials.py",HERE/"stock_loss_paths.py",HERE/"located_score.py")})
    proto=folder/"protocol.json"
    if proto.exists() and read(proto)!=spec:raise ValueError("Different large-unit training protocol")
    save(proto,spec)
    if (folder/"decision.json").exists():return
    quad,error=train(folder,sibling,DEV,("quadrant",),reuse=True)
    if error:
        save(folder/"decision.json",dict(divergence=error,solved=False,promoted=None));return
    def advances(s):
        q=quad[LARGE][s]["quadrant"]
        return (q["score"]>=5+quad[LARGE_NULL][s]["quadrant"]["score"] and
                q["score"]>quad[BASE][s]["quadrant"]["score"] and min(q["ratios"][t] for t in (64,224,448))>=.5)
    eligible=all(advances(s) for s in DEV)
    outcome=dict(quadrant=quad,eligible=eligible,solved=False,promoted=None)
    save(folder/"quadrant-screen.json",outcome)
    if eligible:
        other,error=train(folder,sibling,DEV,("constant","context"),reuse=True)
        outcome["other_effects"]=other
        if not error:
            fresh,error=train(folder/"confirmation",sibling,FRESH,EFFECTS,reuse=False)
            if not error:
                scores={arm:{s:fmean(fresh[arm][s][e]["score"] for e in EFFECTS) for s in FRESH} for arm in ARMS}
                wins={a:sum(scores[LARGE][s]>scores[a][s] for s in FRESH) for a in (BASE,LARGE_NULL,PLAIN_NULL)}
                solved=fmean(scores[LARGE].values())>=95 and min(wins.values())>=4
                outcome.update(confirmation=fresh,confirmation_scores=scores,wins=wins,solved=solved,promoted=LARGE if solved else None)
        if error:outcome["divergence"]=error
    save(folder/"decision.json",outcome)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("folder","gate","sibling"):p.add_argument(x,type=Path)
    a=p.parse_args();main(a.folder.resolve(),a.gate.resolve(),a.sibling.resolve())

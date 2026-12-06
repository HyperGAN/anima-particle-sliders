"""Train a neutral-caption basis architecture and its tied-site control on the fixed toy."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from statistics import fmean
import sys
import time

from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS,HERE,PRODUCT,launch_fit,read,save
from lumen_studio.tangent_basis import MODES

SPATIAL,TIED=MODES
BASE="shared-bilinear"
ARMS=(SPATIAL,TIED,BASE)
DEV=(53113,53201)
FRESH=(54101,54217,54319,54421,54539)


def phase(root,seeds):
    jobs=[(e,a,s) for s in seeds for e in EFFECTS for a in ARMS]
    def worker(slot):
        gpu=slot%2
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
        for effect,arm,seed in jobs[slot::4]:
            dest=root/effect/arm/f"{seed}.json"
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.is_file() and not dest.with_suffix(".diverged.json").exists():
                with dest.with_suffix(".log").open("a") as log:
                    launch_fit([sys.executable,"-u",str(HERE/"effect_trials.py"),"--recipe",arm,
                                "--effect",effect,"--seed",str(seed),"--steps","448","--extended","--located",
                                "--output",str(dest)],gpu,env,log)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker,range(4)))
    result={}
    diverged={}
    for arm in ARMS:
        by_seed={}
        for seed in seeds:
            scores={}
            for effect in EFFECTS:
                dest=root/effect/arm/f"{seed}.json"
                bad=dest.with_suffix(".diverged.json")
                if bad.exists():
                    diverged[str(dest.relative_to(root))]=read(bad);continue
                row=read(dest)
                assert (row["recipe"],row["effect"],row["seed"],row["steps"],row["protocol"],row["training_method"])==(arm,effect,seed,448,PROTOCOL,"stock-unified_v17")
                weights=dest.with_suffix(".weights")
                raw=read(weights/"raw.engine.json")
                assert raw["weights"]=="live" and raw["completed_steps"]==448
                assert all(digest(weights/k)==v for k,v in row["archive"].items())
                ref=root/effect/BASE/f"{seed}.json"
                if ref.is_file():
                    peer=read(ref);assert row["data_sha256"]==peer["data_sha256"] and row["train_norm"]==peer["train_norm"]
                if arm in MODES:
                    assert row["geometry"]["tied_sites"]==(arm==TIED)
                    assert [v["tick"] for v in row["tangent_updates"]]==[1,16,64,224,448]
                    assert row["tangent_updates"][0]["coefficient_gradient_norm"]>0
                if effect=="quadrant":inside=row["diagnostics"]["selected"]["output_energy_in_region"]
                scores[effect]=row["score"]
            if len(scores)==3:by_seed[seed]=dict(effects=scores,score=fmean(scores.values()),inside=inside)
        if len(by_seed)==len(seeds):
            result[arm]=dict(score=fmean(v["score"] for v in by_seed.values()),seeds=by_seed,
                effects={e:fmean(v["effects"][e] for v in by_seed.values()) for e in EFFECTS})
    return result,diverged


def main(folder,projection,smoke,shams):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/"run.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not smoke.exists():time.sleep(10)
    proof=read(smoke)
    assert proof["tangent_updates"][0]["coefficient_gradient_norm"]>0 and proof["recipe"]==SPATIAL
    assert all(digest(smoke.with_suffix(".weights")/name)==v for name,v in proof["archive"].items())
    assert read(projection/"decision.json")["eligible_to_train"]
    for name in ("toy.py","located_score.py","located_shams.py"):
        assert digest(HERE/name)==read(shams)["source"][name]
    files=[Path(__file__),HERE/"tangent_updates.py",HERE/"effect_trials.py",HERE/"located_score.py",HERE/"toy.py",
           HERE/"reachability_screen.py",HERE/"located_archive.py",PRODUCT/"lumen_studio/tangent_basis.py",
           PRODUCT/"lumen_studio_scoped/training.py",PRODUCT/"lumen_studio/backends/anima.py",PRODUCT/"lumen_studio/particles.py"]
    spec=dict(primary=PROTOCOL,dev=list(DEV),fresh=list(FRESH),arms={a:[a,448] for a in ARMS},effects=list(EFFECTS),
              projection=digest(projection/"decision.json"),neon=digest(projection/"neon/answer.md"),smoke=digest(smoke),shams=digest(shams),
              selection="Both development seeds: quadrant >=20 over the tied control, three-effect mean above both controls. Fresh five-seed mean >=95/100, mean quadrant >=20 over tied, and >=4/5 overall wins against both controls.",
              source={str(p.resolve().relative_to(PRODUCT)):digest(p) for p in files})
    proto=folder/"protocol.json"
    if proto.exists() and read(proto)!=spec:raise ValueError("Different spatial-basis protocol")
    save(proto,spec)
    if (folder/"decision.json").exists():return
    dev,errors=phase(folder,DEV)
    def qualifies(s):
        a=dev[SPATIAL]["seeds"][s]
        return a["effects"]["quadrant"]-dev[TIED]["seeds"][s]["effects"]["quadrant"]>=20 and all(a["score"]>dev[c]["seeds"][s]["score"] for c in (TIED,BASE))
    eligible=not errors and all(qualifies(s) for s in DEV)
    result=dict(screen=dev,divergences=errors,eligible=eligible,solved=False,promoted=None)
    save(folder/"screen.json",result)
    if eligible:
        fresh,errors=phase(folder/"confirmation",FRESH)
        result.update(confirmation=fresh,confirmation_divergences=errors)
        if not errors:
            wins={c:sum(fresh[SPATIAL]["seeds"][s]["score"]>fresh[c]["seeds"][s]["score"] for s in FRESH) for c in (TIED,BASE)}
            solved=(fresh[SPATIAL]["score"]>=95 and min(wins.values())>=4 and
                    fresh[SPATIAL]["effects"]["quadrant"]-fresh[TIED]["effects"]["quadrant"]>=20)
            result.update(wins=wins,solved=solved,promoted=SPATIAL if solved else None)
    save(folder/"decision.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("folder","projection","smoke","shams"):p.add_argument(arg,type=Path)
    a=p.parse_args();main(a.folder.resolve(),a.projection.resolve(),a.smoke.resolve(),a.shams.resolve())

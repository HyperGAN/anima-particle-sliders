"""Rank the mixed spatial contender at the same update and example budget as the Anima challenger."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
import os
from pathlib import Path
from statistics import fmean
import sys
import time

from effect_trials import MATCHED_MIX
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE, PRODUCT, launch_fit, read, save

FULL, BASE = "units-noise-only", "baseline"
ARMS = (MATCHED_MIX, FULL, BASE)
EFFECTS = ("constant", "context", "quadrant")
DEV = (71109, 71221, 71333)
FRESH = (81111, 81317, 81529, 81739, 81953)


def verify(path,seed,effect,arm):
    failed=path.with_suffix(".diverged.json")
    if failed.exists():
        q=read(failed)
        if path.exists() or (q["seed"],q["effect"],q["recipe"])!=(seed,effect,arm):
            raise ValueError("Conflicting divergence receipt")
        return dict(diverged=q["reason"],receipt=digest(failed))
    q=read(path)
    raw=path.with_suffix(".weights")
    side=read(raw/"raw.scoped.json")
    opt=side["options"]
    if (q["steps"], side["completed_steps"], q["protocol"],q["training_method"],q["seed"],q["effect"],q["recipe"])!=(
            448,448,PROTOCOL,"stock-unified_v17",seed,effect,arm) or read(raw/"result.json")!=q or not math.isfinite(q["score"]):
        raise ValueError(f"Incorrect native result: {path}")
    if (opt["learning_rates"],opt["batch_size"],opt["total_steps"],opt["preset"],opt["ema_decay"],opt["seed"],opt["response_scale"])!=(
            {"lr":.00075,"d_lr_mult":12.,"prior_lr_mult":40.},2,1024,"unified_v17",None,seed,1.):
        raise ValueError("Batch size, optimizer or sample budget differs")
    geometry=q["geometry"]
    expected="per-site-quadratic" if arm==FULL else "paired-form-mlp"
    if geometry["critic"]!=expected or (arm==MATCHED_MIX and geometry["pair_trial"]!="simplex-mix"):
        raise ValueError("Incorrect generator or critic")
    if q["actual_sigma"]!=opt["sigma"] or (arm==BASE and q["actual_sigma"]!=.15):
        raise ValueError("Incorrect noise")
    if digest(raw/"raw.safetensors")!=side["native_RAW_sha256"] or any(digest(raw/f)!=h for f,h in q["archive"].items()):
        raise ValueError("Archived weights or sidecars differ")
    return dict(score=q["score"],sigma=q["actual_sigma"],datasets=q["data_sha256"],
                fields=side["cache_identity"]["index"]["input_fingerprint"],model=side["model_identity"],
                receipt=digest(path),raw=side["native_RAW_sha256"])


def phase(folder,other,seeds,existing):
    def path_for(seed,effect,arm):
        return existing.get(arm,folder)/effect/arm/f"{seed}.json"
    def fit(job):
        seed,effect,arm=job
        path=path_for(*job)
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.is_file() and not path.with_suffix(".diverged.json").exists():
            gpu=(seeds.index(seed)+EFFECTS.index(effect)+ARMS.index(arm))%2
            product=PRODUCT if arm==MATCHED_MIX else other
            args=[sys.executable,"-u",str(product/"research/paired-transfer/effect_trials.py"),
                  "--seed",str(seed),"--effect",effect,"--recipe",arm,"--extended","--located","--steps","448","--output",str(path)]
            if arm==MATCHED_MIX:args.append("--record-divergence")
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=f"{product}:/tmp/pgan-libs162-fixed")
            with path.with_suffix(".log").open("a") as log:
                launch_fit(args,gpu,env,log,workdir=product)
        verify(path,*job)
    jobs=[(s,e,a) for s in seeds for e in EFFECTS for a in ARMS if a not in existing]
    with ThreadPoolExecutor(2) as pool:list(pool.map(fit,jobs))
    scores={}
    for s in seeds:
        scores[str(s)]={}
        for effect in EFFECTS:
            cells={}
            for arm in ARMS:
                path=path_for(s,effect,arm)
                while not (path.exists() or path.with_suffix(".diverged.json").exists()):
                    time.sleep(30)
                cells[arm]=verify(path,s,effect,arm)
            valid=[q for q in cells.values() if "score" in q]
            if valid and any((q["datasets"],q["fields"],q["model"])!=(valid[0]["datasets"],valid[0]["fields"],valid[0]["model"]) for q in valid):
                raise ValueError("Different backbone, training fields or evaluation scenes")
            if all("score" in cells[a] for a in (MATCHED_MIX,FULL)) and cells[FULL]["sigma"]!=cells[MATCHED_MIX]["sigma"]:
                raise ValueError("Training-derived noise differs")
            scores[str(s)][effect]=cells
    return scores


def summarize(rows):
    by={s:{a:fmean(r[a]["score"] for r in effects.values()) if all("score" in r[a] for r in effects.values())
           else None for a in ARMS} for s,effects in rows.items()}
    means={a:fmean(v[a] for v in by.values()) if all(v[a] is not None for v in by.values()) else None for a in ARMS}
    wins={a:sum(v[MATCHED_MIX]>v[a] for v in by.values()) for a in (BASE,FULL) if None not in (means[a],means[MATCHED_MIX])}
    return dict(backbones=by,means=means,wins=wins)


def advances(summary,minimum):
    return len(summary["wins"])==2 and all(summary["means"][MATCHED_MIX]>summary["means"][arm] and n>=minimum
                                           for arm,n in summary["wins"].items())


def main(folder,other,ref,base):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        native=other/"research/paired-transfer"
        if digest(HERE/"located_score.py")!=digest(native/"located_score.py"):
            raise ValueError("Toy metrics differ")
        spec=dict(metric=PROTOCOL,arms=list(ARMS),development=list(DEV),confirmation=list(FRESH),steps=448,batch=2,
                  rule="Advance only if the mixed spatial generator has higher three-effect mean than both the current base and full challenger, and at least 2/3 paired backbone wins over each. Qualify at 95 mean and >=4/5 wins against both on new backbones.",
                  matched_source=digest(HERE/"effect_trials.py"),control_source=digest(native/"effect_trials.py"),
                  metric_source=digest(HERE/"located_score.py"),driver=digest(Path(__file__)))
        if (folder/"protocol.json").is_file() and read(folder/"protocol.json")!=spec:raise ValueError("Protocol changed")
        save(folder/"protocol.json",spec)
        if (folder/"decision.json").is_file():return
        dev=phase(folder,other,DEV,{FULL:ref,BASE:base})
        summary=summarize(dev)
        result=dict(screen=summary,eligible=advances(summary,2),solved=False,promoted=None)
        save(folder/"development-evidence.json",dev)
        save(folder/"screen.json",result)
        if result["eligible"]:
            fresh=phase(folder/"confirmation",other,FRESH,{})
            final=summarize(fresh)
            result.update(confirmation=final,solved=advances(final,4) and final["means"][MATCHED_MIX]>=95)
            if result["solved"]:result["promoted"]=MATCHED_MIX
            save(folder/"confirmation-evidence.json",fresh)
        save(folder/"decision.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","control_product","full_results","baseline_results"):parser.add_argument(name,type=Path)
    args=parser.parse_args()
    main(args.folder.resolve(),args.control_product.resolve(),args.full_results.resolve(),args.baseline_results.resolve())

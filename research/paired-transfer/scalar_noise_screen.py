"""Compare half, equal and double training-edit noise on the selected grid-free generator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
import os
from pathlib import Path
from statistics import fmean
import sys

from generator_rate_screen import DEV, EFFECTS, SCALAR_GAIN
from located_score import PROTOCOL
from located_screen import digest
from portable_critic_screen import check_pair, receipt
from reachability_screen import HERE, PRODUCT, launch_fit, read, save

FACTORS={"stock":1., "half":.5, "double":2.}
FRESH=(89119,89333,89531,89707,89917,90127,90313,90529,90709)


def audit(path,seed,effect,arm,steps=448):
    factor=FACTORS[arm]
    row=receipt(path,seed,effect,SCALAR_GAIN,steps,generator_rate_factor=2)
    f=read(path if "score" in row else path.with_suffix(".diverged.json"))
    if f.get("noise_factor",1.)!=factor:
        raise ValueError("The noise factor differs from the declared arm")
    if "score" in row:
        g=f["geometry"]
        rms=g["training_edit_rms"]
        if (g["spatial_mask"] is not False or g["field_gain"]!="one-learned-scalar"
                or not math.isclose(factor*rms,row["sigma"],rel_tol=1e-10)
                or not math.isclose(g["feature_scale"],math.hypot(rms,row["sigma"]),rel_tol=1e-12)):
            raise ValueError("The physical noise or the critic's training-field scale differs")
        row.update(edit_rms=rms,unit=f["unit"]["score"],dial=f["selected"]["strength"])
    return row


def matched(cell):
    check_pair(cell)
    good=[r for r in cell.values() if "score" in r]
    for r in good[1:]:
        if any(r[k]!=good[0][k] for k in ("generator_parameters","critic_parameters","edit_rms")):
            raise ValueError("A trainable weight initialization or target scale changed")
        if r["initial_state"]["generator"]!=good[0]["initial_state"]["generator"]:
            raise ValueError("Initial generator buffers differ")


def phase(stage,controls,seeds,candidates,workers):
    rows={str(s):{e:{"stock":audit(controls/e/"scalar-2x"/f"{s}.json",s,e,"stock")} for e in EFFECTS} for s in seeds}
    def fit(seed,effect,arm,gpu):
        dest=stage/effect/arm/f"{seed}.json"
        dest.parent.mkdir(exist_ok=True,parents=True)
        if not (dest.exists() or dest.with_suffix(".diverged.json").exists()):
            cmd=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--recipe",SCALAR_GAIN,"--seed",str(seed),
                 "--effect",effect,"--steps","448","--extended","--located","--generator-rate-factor","2",
                 "--noise-factor",str(FACTORS[arm]),"--output",str(dest)]
            with dest.with_suffix(".log").open("a") as log:
                launch_fit(cmd,gpu,dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),log)
        return seed,effect,arm,audit(dest,seed,effect,arm)
    with ThreadPoolExecutor(workers) as zero, ThreadPoolExecutor(workers) as one:
        futures=[]
        for i,seed in enumerate(seeds):
            for j,effect in enumerate(EFFECTS):
                for k,arm in enumerate(candidates):
                    gpu=(i+j+k)%2
                    futures.append((zero,one)[gpu].submit(fit,seed,effect,arm,gpu))
        for future in futures:
            s,e,a,v=future.result()
            rows[str(s)][e][a]=v
    for effects in rows.values():
        for cell in effects.values():
            matched(cell)
    save(stage/"evidence.json",rows)
    return rows


def assess(rows,arm):
    cells=[c for e in rows.values() for c in e.values()]
    if any("score" not in c[a] for c in cells for a in ("stock",arm)):
        return dict(complete=False)
    ds={s:fmean(c[arm]["score"]-c["stock"]["score"] for c in e.values()) for s,e in rows.items()}
    return dict(complete=True,mean=fmean(ds.values()),by_seed=ds,wins=sum(d>0 for d in ds.values()),
                means={a:fmean(c[a]["score"] for c in cells) for a in ("stock",arm)},
                effects={e:fmean(v[e][arm]["score"]-v[e]["stock"]["score"] for v in rows.values()) for e in EFFECTS},
                unit_difference=fmean(c[arm]["unit"]-c["stock"]["unit"] for c in cells))


def passes(result,wins):
    return result["complete"] and result["mean"]>=1 and result["wins"]>=wins and result["unit_difference"]>=-1


def main(root,sources,workers):
    root.mkdir(exist_ok=True,parents=True)
    with (root/"screen.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rule=dict(metric=PROTOCOL,development=list(DEV),confirmation=list(FRESH),effects=list(EFFECTS),factors=FACTORS,
                  stock="Grid-free caption, one global field gain, 2× G rate, spectrally normalized quadratic critic, response scale 1. Stock unified_v17 with 448 updates, batch 2, horizon 1024.",
                  rule="At each setting, multiply the RMS of the training teacher edit by the noise factor. Keep the measured edit RMS in the quadratic feature scale. Advance the highest mean candidate with at least a one-point calibrated gain, two of three backbone wins and at most a one-point nominal loss. Advance both in an exact tie. Confirmation requires the same point margins and seven of nine wins. Preserve divergences.",
                  source={str(f.relative_to(PRODUCT)):digest(f) for f in (Path(__file__),HERE/"effect_trials.py",
                          HERE/"located_archive.py",HERE/"portable_critic_screen.py",PRODUCT/"lumen_studio_scoped/training.py")})
        spec=root/"protocol.json"
        if spec.exists() and read(spec)!=rule:
            raise ValueError("The noise registration changed")
        save(spec,rule)
        candidate_arms=("half","double")
        pilot={"stock":audit(sources/"cycle-scalar-rates-pilot/rate-2.json",75131,"constant","stock",1)}
        for a in candidate_arms:
            pilot[a]=audit(sources/"cycle-relative-noise-smokes"/(a+".json"),75131,"constant",a,1)
        matched(pilot)
        save(root/"pilot.json",pilot)
        dev=phase(root/"development",sources/"cycle-scalar-rates/448",DEV,candidate_arms,workers)
        results={a:assess(dev,a) for a in candidate_arms}
        eligible=[a for a in candidate_arms if passes(results[a],2)]
        peak=max((results[a]["mean"] for a in eligible),default=None)
        leaders=[a for a in eligible if results[a]["mean"]==peak]
        save(root/"development-scores.json",results)
        confirmation={}
        if leaders:
            rows=phase(root/"confirmation",sources/"cycle-independent-scalar-rates/independent",FRESH,leaders,workers)
            confirmation={a:assess(rows,a) for a in leaders}
        save(root/"decision.json",dict(development=results,advanced=leaders,confirmation=confirmation,
                                      qualified=[a for a,v in confirmation.items() if passes(v,7)]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("sources",type=Path)
    p.add_argument("--workers-per-gpu",type=int,default=3)
    a=p.parse_args()
    main(a.output,a.sources,a.workers_per_gpu)

"""Separate a spatial softmax from its uniform bypass in frozen, independently trained sliders."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
from statistics import fmean
import sys

from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS, HERE, PRODUCT, launch_fit, read, run_fits, save
from spatial_mixture_replay import DOSES, TEMPERATURES, key

SEEDS=(46301,46411)
GLOBAL=("context","constant")


def baseline_fits(folder):
    return run_fits(folder/"fitted",["simplex-mix"],SEEDS,{"simplex-mix":("simplex-mix",448)},
                    located=True,workers=2,effects=GLOBAL,record_divergence=True)


def stage(folder, original, effect, phase):
    output=folder/"replay"/effect
    output.mkdir(parents=True,exist_ok=True)
    def worker(pair):
        gpu,s=pair
        fit=(original if effect=="quadrant" else folder/"fitted")/effect/"simplex-mix"/f"{s}.json"
        dest=output/f"{phase}-{s}.json"
        if not dest.exists():
            cmd=[sys.executable,"-u",str(HERE/"spatial_mixture_replay.py"),str(fit),str(dest),phase]
            if phase=="heldout":
                cmd.extend(["--choice",str(output/"choice.json"),"--calibration",str(output/f"calibration-{s}.json")])
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=f"{PRODUCT}:/tmp/pgan-libs162-fixed")
            with dest.with_suffix(".log").open("a") as log:
                launch_fit(cmd,gpu,env,log)
        q=read(dest)
        if q["effect"]!=effect or q["seed"]!=s or q["fit_sha"]!=digest(fit):
            raise ValueError("Replay and native fit differ")
        return s,q
    with ThreadPoolExecutor(2) as pool:
        return dict(pool.map(worker,enumerate(SEEDS)))


def compare(folder,original,effect,temp=None):
    cal=stage(folder,original,effect,"calibration")
    if temp is None:
        temp=max(TEMPERATURES,key=lambda t:(fmean(q["policies"][key("pure",t)]["selected"]["score"] for q in cal.values()),-t))
    out=folder/"replay"/effect
    choice=dict(temperature=temp,calibrations={str(s):digest(out/f"calibration-{s}.json") for s in SEEDS})
    path=out/"choice.json"
    if path.exists() and read(path)!=choice:raise ValueError("Frozen calibration choice differs")
    save(path,choice)
    held=stage(folder,original,effect,"heldout")
    rows={}
    for s in SEEDS:
        c=cal[s]["policies"];h=held[s]["selected"];k=key("pure",temp)
        rows[str(s)]=dict(cal_trained=c["learned-1"]["selected"]["score"],cal_flat=c["flat-1"]["selected"]["score"],
            cal_pure=c[k]["selected"]["score"],cal_pure_drop=c[k]["drop"],cal_trained_drop=c["learned-1"]["drop"],
            held_trained=h["learned-1"]["intact"]["score"],held_flat=h["flat-1"]["intact"]["score"],
            held_pure=h[k]["intact"]["score"],held_pure_drop=h[k]["drop"],held_trained_drop=h["learned-1"]["drop"],
            held_pure_inside=h[k]["intact"]["diagnostics"]["output_energy_in_region"],
            held_pure_spill=h[k]["intact"]["full_spill"],held_learned_at_temperature=h[key("learned",temp)]["intact"]["score"],
            held_pure_at_one=h["pure-1"]["intact"]["score"],weights=held[s]["raw_sha"],data=held[s]["fit_sha"])
    return dict(temperature=temp,rows=rows)


def main(folder,original,shams):
    lock=(folder/"run.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    receipt=read(folder/"neon/receipt.json")
    assert receipt["reported_model"]=="google/gemini-4-neon" and digest(folder/"neon/answer.md")==receipt["answer_sha256"]
    for n in ("toy.py","located_score.py","located_shams.py"):assert digest(HERE/n)==read(shams)["source"][n]
    files=[Path(__file__),*(HERE/n for n in ("spatial_mixture_replay.py","effect_trials.py","reachability_screen.py",
        "toy.py","located_score.py","located_archive.py")),PRODUCT/"lumen_studio/coordinate_gate.py",
        PRODUCT/"lumen_studio_scoped/training.py",PRODUCT/"lumen_studio/particles.py"]
    spec=dict(primary=PROTOCOL,seeds=list(SEEDS),effects=list(EFFECTS),temperatures=list(TEMPERATURES),doses=list(DOSES),
        neon=receipt["answer_sha256"],previous=digest(original/"decision.json"),shams=digest(shams),
        rules="On each seed choose dose only on calibration. Select one common pure-routing temperature across both quadrant "
        "calibrations, then freeze it across all three effects. On both quadrant calibrations pure T>1 must beat the calibrated "
        "native by >=12, exceed flat, and increase the intact-minus-permuted drop. Global constant and context calibration "
        "scores may lose at most 2 each with the same temperature. Holdout measures replication. Native learned replay and "
        "quadrant reassignments must match the original. All interventions are diagnostics. The four global baseline "
        "fits train stock RAW on their own effects at 448 updates using the original study recipe.",
        source={str(p.relative_to(PRODUCT)):digest(p) for p in files})
    dest=folder/"protocol.json"
    if dest.exists() and read(dest)!=spec:raise ValueError("Mixture routing protocol changed")
    save(dest,spec)
    if (folder/"decision.json").exists():return
    # The independent baseline fits have no dependency on decisions about the frozen mask.
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(baseline_fits,folder)
        spatial=compare(folder,original,"quadrant")
        local={s:spatial["temperature"]>1 and r["cal_pure"]>=r["cal_trained"]+12 and r["cal_pure"]>r["cal_flat"]
               and r["cal_pure_drop"]>r["cal_trained_drop"] for s,r in spatial["rows"].items()}
        save(folder/"quadrant.json",dict(spatial=spatial,criteria=local,diagnostic=True))
        failures=future.result()
    if failures:
        save(folder/"decision.json",dict(divergences=failures,spatial=spatial,criteria=local,solved=False,promoted=None));return
    effects={"quadrant":spatial}
    for e in GLOBAL:effects[e]=compare(folder,original,e,spatial["temperature"])
    preserves=all(r["cal_pure"]>=r["cal_trained"]-2 for e in GLOBAL for r in effects[e]["rows"].values())
    passed=all(local.values()) and preserves
    means={s:{k:fmean(effects[e]["rows"][str(s)][k] for e in EFFECTS) for k in ("held_trained","held_pure")} for s in SEEDS}
    save(folder/"decision.json",dict(diagnostic=True,solved=False,promoted=None,eligible=passed,global_preserved=preserves,
        spatial_gate=local,mean=means,effects=effects))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("folder","original","shams"):p.add_argument(n,type=Path)
    a=p.parse_args();main(a.folder.resolve(),a.original.resolve(),a.shams.resolve())

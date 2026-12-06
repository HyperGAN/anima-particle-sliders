"""Compare the two paired cycle28 critics on fresh, content-local effect transitions."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
from statistics import fmean, stdev
import sys
import subprocess

from effect_trials import LOCAL_FIELDS, NORM_ARMS
from reachability_screen import HERE, PRODUCT, launch_fit
from toy import COSMOS, UNET


SEEDS = (711031, 712117, 713203)
FAMILIES = (COSMOS, UNET)
RULE = dict(
    seeds=SEEDS, families=FAMILIES, effects=LOCAL_FIELDS, arms=NORM_ARMS, fit_seed=1, steps=448,
    horizon=1024, batch=2, rates={"G":.00075,"D":.009,"particles":.03}, sigma=.15, response_scale=1.,
    training="RAW/no EMA, stock unified_v17 0.16.2, original cycle28 Q/K/V/O generator. Both critics start with the same effective weights from the shipped critic's first spectral power iteration. The shipped critic continues its usual train-time updates. The second uses ordinary trainable linear matrices.",
    scenes="Exposed 16 balanced training trajectories (both paths, ten timesteps). Fresh 64 calibration and 128 evaluation scenes, same neutral latents, model, conditions and teacher fields within each paired comparison.",
    effects_description="Rank the sixteen spatial sites by initial neutral latent channel 2, exactly 8 included, stable ties. Upper sites receive a signed tanh(2z) shear; lower sites receive tanh(2z)^2 minus its training mean. z is neutral field channel 1 standardized on exposed training trajectories. Perturb only channel 0 inside the support. After each teacher scheduler step restore the neutral latent outside support so the protected scene is unchanged. Generator/critic receive no mask. Diffuse evaluation reference uses the full-field version of each operator.",
    primary="Difference no-SN minus SN, in located-effect-transition-v2 points at nominal strengths 0.5 and 1 (half/full weighted 1:2). Score is measured on held-out scenes; calibration-selected scores, half/full directional gains and spill are secondary. Pair by model seed and report every difference, sample range and descriptive two-sided 95% paired t interval with 2 df per cell. Three seeds cannot establish population equivalence.",
    adequacy="No recorded divergence, all four family/effect cell mean differences >= -1 point, and at least two of three paired models per cell >= -1. If both controls are <=1 nominal point in a cell, mark the comparison insensitive there and decline to infer necessity even if numerical adequacy passes.",
    execution="Existing per-GPU admission locks and 10500 MiB floor, at most 3/7 concurrent toy fits on cards 0/1 including pre-existing workers; no new synthesis or real slider evaluation.",
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".tmp").write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    path.with_suffix(".tmp").replace(path)


def protocol(root):
    code = (HERE/"toy.py", HERE/"effect_trials.py", HERE/"local_spectral_transfer.py",
            HERE/"located_score.py", HERE/"reachability_screen.py", PRODUCT/"lumen_studio_scoped/training.py")
    record = json.loads(json.dumps(dict(RULE, source={str(p.relative_to(PRODUCT)):sha256(p.read_bytes()).hexdigest() for p in code})))
    path = root/"protocol.json"
    if path.exists():
        if record != json.loads(path.read_text()):
            raise ValueError("Registered study differs")
    else:
        write(path, record)
    return record


def path_for(root, family, effect, arm, seed):
    return root/family/effect/arm/f"{seed}.json"


def native_headroom(gpu, free):
    """Keep the serialized native queue's requested GPU memory ahead of new toys."""
    fleet = Path("/mnt/nvme/sliders/studio-cycle28-fleet-20261206")
    if not fleet.is_dir():
        return True
    current = [int(s) for s in subprocess.check_output(
        ["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"], text=True).split()]
    projected = current.copy()
    for p in (fleet/"checks").glob("*.gpu.json"):
        r = json.loads(p.read_text())
        if r.get("status") == "running" and "index" in r:
            i = r["index"]
            if i == gpu:
                own = sum(int(line.split(",")[1]) for line in subprocess.check_output(
                    ["nvidia-smi","-i",str(i),"--query-compute-apps=pid,used_memory",
                     "--format=csv,noheader,nounits"],text=True).splitlines()
                    if line.split(",")[0].strip() == str(r["pid"]))
                if free < max(0, r["admission_mib"] - own) + 450:
                    return False
            # This card is available to the next serial proof after release.
            projected[i] = max(projected[i],r["start_free_mib"]-450*3)
    pending = [d["free_mib"] for p in (fleet/"proof-queue").glob("*.json")
               if not (fleet/"checks"/((d:=json.loads(p.read_text()))["job"]+".gpu.json")).exists()]
    if pending and projected[gpu] >= projected[1-gpu] and projected[1-gpu] < max(pending):
        if projected[gpu] < max(pending) + 450:
            return False
    return True


def run(root):
    import fcntl
    from queue import Empty, Queue
    jobs = Queue()
    for seed, family, effect, arm in product(SEEDS, FAMILIES, LOCAL_FIELDS, NORM_ARMS):
        jobs.put((family,effect,arm,seed))
    def worker(gpu):
        while True:
            try:
                family,effect,arm,seed = jobs.get_nowait()
            except Empty:
                return
            path = path_for(root, family, effect, arm, seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() or path.with_suffix(".diverged.json").exists():
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), ANIMA_TOY_MAX_ACTIVE_FITS=str((3,7)[gpu]))
            args = [sys.executable,"-u",str(HERE/"effect_trials.py"),"--effect",effect,"--recipe",arm,
                    "--seed",str(seed),"--fit-seed","1","--steps","448","--backbone",family,
                    "--training-scenes","16","--trajectory-schedule","studio10","--extended","--located","--output",str(path)]
            with path.with_suffix(".log").open("a") as log:
                launch_fit(args,gpu,env,log,can_start=native_headroom)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(10) as pool:
            workers = [pool.submit(worker,g) for g in (0,1,1,0,1,1,0,1,1,1)]
            for job in workers: job.result()
        write(root/"decision.json", summarize(root))


def summarize(root):
    cells={}
    for family,effect in product(FAMILIES, LOCAL_FIELDS):
        paired=[]
        for seed in SEEDS:
            values={}
            for arm in NORM_ARMS:
                path=path_for(root,family,effect,arm,seed)
                fail=path.with_suffix(".diverged.json")
                if fail.exists():
                    values[arm]={"failure":json.loads(fail.read_text())}
                    continue
                row=json.loads(path.read_text())
                a=row["paired_ablation"]
                assert (row["recipe"],row["backbone"],row["effect"],row["seed"],row["fit_seed"],row["steps"]) == (arm,family,effect,seed,1,448)
                assert row["protocol"]=="located-effect-transition-v2" and row["training_method"]=="stock-unified_v17"
                assert (a["target_sites"],a["total_sites"],a["protected_endpoint_max_error"])==(8,16,0)
                assert row["actual_sigma"]==.15 and row["schedule_horizon"]==1024 and row["training_selection"]["exposed_scenes"]==16
                assert a["trained_spectral_hooks"]==(3 if arm==NORM_ARMS[0] else 0)
                assert row["geometry"]["spectral_norm"]==(arm==NORM_ARMS[0])
                raw=path.with_suffix(".weights")/"raw.safetensors"
                assert sha256(raw.read_bytes()).hexdigest()==row["archive"]["raw.safetensors"]
                values[arm]=dict(unit=row["unit"],selected=row["selected"],half_direction=a["nominal_half"],
                                full_direction=row["diagnostics"]["unit"],initial=a["initial"],raw=row["archive"]["raw.safetensors"],
                                model=a["backbone"],scenes=row["data_sha256"],teacher=a["training_teacher"],curve=row["curved_teacher"])
            pair=dict(seed=seed,arms=values)
            if all("failure" not in v for v in values.values()):
                sn,free=values.values()
                for k in ("initial","model","scenes","teacher","curve"): assert sn[k]==free[k],k
                pair["delta"]=free["unit"]["score"]-sn["unit"]["score"]
            paired.append(pair)
        cell={"pairs":paired}
        if all("delta" in p for p in paired):
            ds=[p["delta"] for p in paired]
            m=fmean(ds);half=4.30265272975*stdev(ds)/math.sqrt(len(ds))
            means={a:fmean(p["arms"][a]["unit"]["score"] for p in paired) for a in NORM_ARMS}
            cell.update(nominal_means=means,delta=m,delta_range=[min(ds),max(ds)],paired_t95=[m-half,m+half],
                        adequate=m>=-1 and sum(v>=-1 for v in ds)>=2, above_floor=max(means.values())>1)
        cells[family+"/"+effect]=cell
    return dict(cells=cells,adequate=all(c.get("adequate",False) for c in cells.values()),
                informative=all(c.get("above_floor",False) for c in cells.values()))


if __name__ == "__main__":
    root=Path(sys.argv[1]); protocol(root)
    if len(sys.argv)==2: run(root)

"""Compare the three Studio finalists on sixteen miniature ten-step Turbo trajectories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from statistics import fmean
import sys

from generator_rate_screen import DEV, EFFECTS, SCALAR_GAIN, matched, record
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE, PRODUCT, launch_fit, read, save
from sixteen_teacher_screen import ARMS, cache_index
from toy import COSMOS, runtime

STAGES = {"development": DEV, "confirmation": (431113, 432323, 433339, 434383, 435449)}
SCHEDULE = "studio10"


def fixture(root, native_root):
    """Replay every available adjacent latent from the three frozen native teacher caches."""
    import torch

    rt = runtime(75131, "cpu", trajectory_schedule=SCHEDULE)
    jobs = ("1e92d6f0-b6bb-47c4-948a-c27b4922b05e", "acda67b4-3d11-444f-ba86-dceaa5652b82",
            "bbf25720-ac8c-4bf9-98a7-46b599ba3b58")
    checked = {}
    for job in jobs:
        shared = Path(read(native_root / "anima-v2" / job / "comparison.json")["inputs"])
        folder = shared / "targets"
        index_path = folder / "index.json"
        if digest(index_path) != read(shared / "prepared.json")["files"]["targets/index.json"]:
            raise ValueError("The claimed frozen native index changed")
        shards = read(index_path)["shards"]
        if len(shards) != 16 or any(s["count"] != 20 for s in shards):
            raise ValueError("Expected sixteen native teacher pairs")
        transitions = 0
        for shard in shards:
            path = folder / shard["path"]
            if digest(path) != shard["sha256"]:
                raise ValueError("The indexed Studio teacher changed")
            rows = torch.load(path, weights_only=True, map_location="cpu")["records"]
            for start, side in ((0,"neutral"), (10,"positive")):
                scheduler = rt.scheduler(10)
                for i, t in enumerate(scheduler.timesteps):
                    row = rows[start+i]
                    if (row["position"], row["timestep"], row["trajectory"]) != (i, float(t), side):
                        raise ValueError("Studio teacher timestep or trajectory differs")
                    advanced = rt.step(scheduler, row[side], t, row["latent"])
                    if i < 9:
                        torch.testing.assert_close(advanced, rows[start+i+1]["latent"], rtol=0, atol=0)
                        transitions += 1
        checked[job] = dict(index_sha256=digest(index_path), exact_transitions=transitions, shards=len(shards))
    old = root / "cycle-sixteen-teachers-pilot/16.json"
    pilots = root / "cycle-studio-tenstep-pilot"
    a, b = (record(p,75131,"constant","scalar-2x",1) for p in (old, pilots / "legacy4-scalar-2x.json"))
    if any(a[k] != b[k] for k in ("raw","score","initial_state","teacher","inputs","data")):
        raise ValueError("The legacy four-step pilot changed")
    times = list(rt.teacher_times)
    new = {arm: checked_fit(pilots / f"studio10-{arm}.json",75131,"constant",arm,times,1)
           for arm in ("baseline","scalar-2x")}
    matched(new)
    if a["data"] != new["scalar-2x"]["data"] or a["teacher"] == new["scalar-2x"]["teacher"]:
        raise ValueError("Expected the same original scenes and different teacher trajectories")
    return dict(native_jobs=checked, teacher_timesteps=times, legacy_raw=a["raw"], new_pilots=new)


def checked_fit(path, seed, effect, arm, times, steps=448, *, backbone=COSMOS, critic_rate_factor=1.):
    row = record(path, seed, effect, arm, steps, critic_rate_factor=critic_rate_factor)
    doc = read(path if "score" in row else path.with_suffix(".diverged.json"))
    if doc.get("trajectory_schedule") != SCHEDULE:
        raise ValueError("Wrong trajectory schedule")
    if "score" not in row:
        if doc["training_scenes"] != 16 or doc["backbone"] != backbone:
            raise ValueError("Divergence belongs to a different training set")
        return row
    idx = cache_index(path)
    sel = doc["training_selection"]
    if (doc["teacher_timesteps"] != times or row["model"] != dict(model=backbone,seed=seed,protocol="multi-effect-v1",trajectory_schedule=SCHEDULE)
            or len(idx["shards"]) != 16 or any(s["count"] != 20 for s in idx["shards"])
            or [s["path"] for s in idx["shards"]] != [f"scene-{i}.pt" for i in range(16)]
            or idx["selection"] != sel or (sel["exposed_scenes"], sel["exposed_rows"], sel["family_counts"]) != (16,320,[4]*4)):
        raise ValueError("Expected a native ten-step two-trajectory fit on a balanced sixteen-scene set")
    return row


def evidence(root, stage, times):
    rows = {}
    for seed in STAGES[stage]:
        cells = {}
        for effect in EFFECTS:
            cell = {arm:checked_fit(root/stage/effect/arm/f"{seed}.json", seed,effect,arm,times) for arm in ARMS}
            matched(cell)
            cells[effect] = cell
        rows[str(seed)] = cells
    return rows


def summarize(rows):
    result = {}
    for arm in ARMS:
        if any("score" not in v[arm] for effects in rows.values() for v in effects.values()):
            result[arm] = dict(complete=False)
            continue
        seeds = {s:fmean(v[arm]["score"] for v in effects.values()) for s,effects in rows.items()}
        effects = {e:fmean(v[e][arm]["score"] for v in rows.values()) for e in EFFECTS}
        unit = fmean(v[arm]["unit_score"] for cells in rows.values() for v in cells.values())
        result[arm] = dict(complete=True, mean=fmean(seeds.values()), by_seed=seeds, effects=effects, nominal=unit)
        if arm != "baseline" and result["baseline"]["complete"]:
            diff = {s:v-result["baseline"]["by_seed"][s] for s,v in seeds.items()}
            result[arm]["versus_base"] = dict(mean=fmean(diff.values()),wins=sum(v>0 for v in diff.values()),by_seed=diff)
    return result


def decision(rows):
    stages = {s:summarize(v) for s,v in rows.items()}
    confirmed = stages["confirmation"]
    supported = [a for a in ARMS[1:] if (v:=confirmed[a].get("versus_base")) and v["mean"]>0 and v["wins"]>=4]
    return dict(stages=stages, supported=supported, solved=[a for a in supported if confirmed[a]["mean"]>=95])


def main(root, sources, native_root):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = dict(metric=PROTOCOL, schedule=SCHEDULE, arms=list(ARMS), stages={s:list(v) for s,v in STAGES.items()},
                        teacher="Sixteen simulated training scenes with two ten-step paths each. TurboRuntime.scheduler and TurboRuntime.step drive training, calibration and held-out trajectories, starting with float32 noise. Re-estimate the simulated teacher endpoint scale on the original 64 training fixtures before selecting the sixteen shards. Estimate the scalar critic noise from the exposed shards only.",
                        training="448 stock unified_v17 updates, seed matched per backbone and effect, batch two, RAW. The 64 calibration and 128 held-out scenes per effect use the original neutral scene families and the ten-step task's teachers.",
                        rule="Confirm a scalar lead over the shipped base with a positive mean and at least four of five paired backbone wins on the five new confirmation seeds. Report both rates, nominal strengths, all effects and diverged fits. A score of 95 is still required to solve the toy. Compare recipes within this trajectory. These scores do not rank previously published four-step results.",
                        source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__), HERE/"effect_trials.py",
                            HERE/"teacher_subset.py", HERE/"located_archive.py", HERE/"toy.py", HERE/"located_score.py",
                            PRODUCT/"lumen_studio/backends/anima.py", PRODUCT/"configs/anima/converted-model.lock.json")})
        spec = root / "protocol.json"
        if spec.exists() and read(spec) != protocol:
            raise ValueError("Registered study changed")
        save(spec,protocol)
        pilot = fixture(sources,native_root)
        save(root/"pilot.json",pilot)
        def fit(stage,seed,effect,arm,gpu):
            path = root/stage/effect/arm/f"{seed}.json"
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists() or path.with_suffix(".diverged.json").exists():
                return
            args = [sys.executable,"-u",str(HERE/"effect_trials.py"),"--recipe","baseline" if arm=="baseline" else SCALAR_GAIN,
                    "--seed",str(seed),"--effect",effect,"--steps","448","--extended","--located","--training-scenes","16",
                    "--trajectory-schedule",SCHEDULE,"--output",str(path)]
            if arm != "baseline":
                args += ["--generator-rate-factor","2" if arm=="scalar-2x" else "4"]
            with path.with_suffix(".log").open("a") as log:
                launch_fit(args,gpu,dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),log)
        futures = []
        with ThreadPoolExecutor(3) as zero, ThreadPoolExecutor(7) as one:
            for stage,seeds in STAGES.items():
                for i,seed in enumerate(seeds):
                    for j,effect in enumerate(EFFECTS):
                        gpu = 0 if (3*i+j)%4==0 else 1
                        for arm in ARMS:
                            futures.append((zero,one)[gpu].submit(fit,stage,seed,effect,arm,gpu))
            for future in futures:
                future.result()
        rows = {s:evidence(root,s,pilot["teacher_timesteps"]) for s in STAGES}
        save(root/"evidence.json",rows)
        save(root/"decision.json",decision(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output","sources","native_root"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    main(args.output,args.sources,args.native_root)

"""Test whether teaching strength and direction change the grid-free learning-rate ranking."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
from queue import Empty, Queue
from statistics import fmean

from caption_layout_transfer import ARMS, COSMOS, FAMILIES, FIT_SEED, SEEDS, check, compare_inputs, files, matched
from field_teacher_transfer import run_fit
from located_score import PROTOCOL
from partial_teachers import MIXTURES, exposed_full_ids
from reachability_screen import HERE, PRODUCT, read, save
from located_screen import digest
from sixteen_teacher_screen import cache_index

CLEAN="all-full"
MIXES=(CLEAN,*MIXTURES)
TASKS=("constant","quadrant")
BASE,TWO,FOUR=ARMS


def checked(path,seed,effect,role,family,times,mode,steps=448):
    row=check(path,seed,effect,role,family,times,steps)
    if "score" not in row:
        if read(path.with_suffix(".diverged.json")).get("teacher_mixture",CLEAN)!=mode:
            raise ValueError("Divergence belongs to a different teacher mixture")
        return row
    doc=read(path)
    noise=doc["geometry"].get("training_edit_rms")
    if role!=BASE and noise!=row["sigma"] or role==BASE and row["sigma"]!=.15:
        raise ValueError("The critic noise rule differs from the native recipe")
    details=doc.get("teacher_mixture")
    full=exposed_full_ids(seed)
    if mode==CLEAN:
        if details is not None:
            raise ValueError("Control contains partial teachers")
    elif (details["mode"]!=mode or details["full_ids"]!=full
         or details["partial_ids"]!=[i for i in range(16) if i not in full] or details["original"]==details["applied"]):
        raise ValueError("Partial teacher identities differ")
    return dict(row,mixture=details,shards=[s["sha256"] for s in cache_index(path)["shards"]],
                norm=doc["train_norm"])


def compare_mixtures(group,seed):
    clean=group[CLEAN]
    if "score" not in clean:
        return
    for mode,row in group.items():
        if mode==CLEAN or "score" not in row:
            continue
        common=[i for i,(x,y) in enumerate(zip(clean["shards"],row["shards"],strict=True)) if x==y]
        if row["initial_state"] and row["initial_state"]["generator"]!=clean["initial_state"]["generator"]:
            raise ValueError("Generator initialization changed")
        if (common!=exposed_full_ids(seed) or any(row[k]!=clean[k] for k in ("model","data","norm","generator_parameters","critic_parameters"))
                or row["teacher"]==clean["teacher"]):
            raise ValueError("A training shard outside the eleven partial teachers or the frozen model changed")
    usable=[r for r in group.values() if r.get("mixture") and "score" in r]
    if len({r["mixture"]["original"] for r in usable})>1 or len({r["mixture"]["applied"] for r in usable})!=len(usable):
        raise ValueError("The two partial designs did not alter the same original targets")


def pilot(root,sources,times):
    result={}
    seed=75131
    for family in FAMILIES:
        rows={mode:checked(root/"pilot"/family/(mode+".json"),seed,"constant",TWO,family,times,mode,1) for mode in MIXES}
        old=check(sources/"cycle-studio-fit-seed-pilot"/(family+"-1.json"),seed,"constant",TWO,family,times,1)
        if any("score" not in r for r in rows.values()) or any(old[k]!=rows[CLEAN][k] for k in ("raw","initial_state","score","teacher","data")):
            raise ValueError("The native one-update control failed to reproduce")
        compare_mixtures(rows,seed)
        result[family]=rows
    return result


def evidence(root,sources,times):
    data={family:{} for family in FAMILIES}
    for seed in SEEDS:
        for family in FAMILIES:
            groups={}
            for effect in TASKS:
                mixes={}
                for mode in MIXES:
                    where=sources/"cycle-studio-fit-seed" if mode==CLEAN else root/mode
                    rows={a:checked(files(where/family,seed,effect,a),seed,effect,a,family,times,mode) for a in ARMS}
                    matched(rows)
                    mixes[mode]=rows
                for arm in ARMS:
                    compare_mixtures({mode:rows[arm] for mode,rows in mixes.items()},seed)
                groups[effect]=mixes
            data[family][str(seed)]=groups
        for effect in TASKS:
            for mode in MIXES:
                for arm in ARMS:
                    compare_inputs(*(data[family][str(seed)][effect][mode][arm] for family in FAMILIES))
    return data


def summarize(data):
    families={}
    for family,models in data.items():
        tasks={}
        for effect in TASKS:
            summaries={}
            gap={}
            for mode in MIXES:
                cells=[v[effect][mode] for v in models.values()]
                scores={}
                for arm in ARMS:
                    rs=[c[arm] for c in cells]
                    scores[arm]=dict(score=fmean(r["score"] for r in rs),nominal=fmean(r["unit_score"] for r in rs)) if all("score" in r for r in rs) else None
                diffs={s:v[effect][mode][FOUR]["score"]-v[effect][mode][TWO]["score"] for s,v in models.items()
                       if all("score" in v[effect][mode][a] for a in (TWO,FOUR))}
                gap[mode]=diffs
                summaries[mode]=dict(scores=scores,rate_difference=fmean(diffs.values()) if len(diffs)==len(SEEDS) else None)
            for mode in MIXTURES:
                interaction={s:v-gap[CLEAN][s] for s,v in gap[mode].items() if s in gap[CLEAN]}
                valid=len(interaction)==len(SEEDS)
                avg=fmean(interaction.values()) if valid else None
                wins=sum(d>0 for d in interaction.values())
                summaries[mode].update(interaction=interaction,mean_interaction=avg,positive_models=wins,
                    favors_higher_rate=valid and avg>0 and wins>=4,
                    reversal=valid and summaries[CLEAN]["rate_difference"]<0<summaries[mode]["rate_difference"])
            tasks[effect]=summaries
        families[family]=tasks
    return dict(families=families, localized_shift=[m for m in MIXTURES if all(v["quadrant"][m]["favors_higher_rate"] for v in families.values())],
                localized_reversal=[m for m in MIXTURES if all(v["quadrant"][m]["favors_higher_rate"] and v["quadrant"][m]["reversal"] for v in families.values())])


def main(root,sources):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=dict(metric=PROTOCOL,seeds=list(SEEDS),backbones=list(FAMILIES),arms=list(ARMS),fit_seed=FIT_SEED,
            mixtures=list(MIXES),tasks=list(TASKS),
            motivation="One blind reading of the real Prismatic teachers found five clear and eleven partial positives. On real Prismatic, 4x produced a larger held-out effect than 2x. Test whether inconsistent training teachers can change that ranking on the toy. The synthetic half-strength and rotated directions are experimental manipulations, not measurements of those real images.",
            design="Retain the original training normalization and pristine calibration and held-out targets. Keep five of the sixteen exposed full teacher shards byte-identical, spanning all four scene families. Alter only the other eleven: half the magnitude with the same direction, or half the magnitude with cosine 0.5 to the intended edit. Use the same five IDs across rates, families and effects. The native measured-noise rule follows the actual exposed fields. Every new fit uses the same 448 stock updates and Studio seed 1.",
            rule="Primary comparison is the change in (4x minus 2x) on the localized task relative to all-full teachers. A mixture favors the higher rate if the change is positive on average and on at least four of five paired models in BOTH families. Call a rank reversal only when 2x has a higher mean on clean teachers and 4x has a higher mean on that mixture in each family. Report the shipped base, unit dial and the broad effect separately.",
            source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"partial_teachers.py",HERE/"effect_trials.py",
                    HERE/"located_archive.py",HERE/"field_teacher_transfer.py",HERE/"test_partial_teachers.py")})
        if (root/"protocol.json").exists() and read(root/"protocol.json")!=spec:
            raise ValueError("Partial-teacher registration changed")
        save(root/"protocol.json",spec)
        times=read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        with ThreadPoolExecutor(3) as pool:
            jobs=[pool.submit(run_fit,root/"pilot"/family/(mode+".json"),75131,"constant",TWO,family,gpu,1,teacher_mixture=mode)
                  for family in FAMILIES for mode,gpu in zip(MIXES,(0,1,1),strict=True)]
            for j in jobs:
                j.result()
        save(root/"pilot.json",pilot(root,sources,times))
        queue=Queue()
        for seed in SEEDS:
            for effect in TASKS:
                for mode in MIXTURES:
                    for family in FAMILIES:
                        for arm in ARMS:
                            queue.put((seed,effect,mode,family,arm))
        def worker(gpu):
            while True:
                try:
                    seed,effect,mode,family,arm=queue.get_nowait()
                except Empty:
                    return
                path=files(root/mode/family,seed,effect,arm)
                run_fit(path,seed,effect,arm,family,gpu,448,teacher_mixture=mode)
                checked(path,seed,effect,arm,family,times,mode)
        with ThreadPoolExecutor(10) as pool:
            jobs=[pool.submit(worker,gpu) for gpu in (0,1,1,0,1,1,0,1,1,1)]
            for j in jobs:
                j.result()
        rows=evidence(root,sources,times)
        save(root/"evidence.json",rows)
        save(root/"decision.json",summarize(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("sources",type=Path)
    args=p.parse_args()
    main(args.root,args.sources)

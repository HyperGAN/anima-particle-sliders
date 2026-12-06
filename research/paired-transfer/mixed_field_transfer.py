"""Test the frozen architecture choice on previously unseen mixtures of caption and field edits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
from pathlib import Path
from queue import Empty,Queue
from statistics import fmean

from caption_layout_transfer import ARMS, COSMOS, FAMILIES, check, files
from caption_location_replication import SEEDS
from effect_trials import MIXED_FIELDS
from field_predictability_screen import LOCAL, POLICY, TWO, assignment, audit_group, candidate, fit
from field_teacher_transfer import run_fit
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE,PRODUCT,read,save

ARMS_WITH_HEAD=(*ARMS,LOCAL)


def verify(path,seed,e,arm,family,times,steps):
    measured=(candidate(path,seed,e,arm,times,steps,family=family) if arm==LOCAL else check(path,seed,e,arm,family,times,steps))
    if "score" in measured:
        doc=read(path)
        mix=doc["mixed_teacher"]
        norm=doc["train_norm"]
        if (mix["weight"]!=MIXED_FIELDS[e] or mix["training_scenes"]!=16 or mix["neutral_timesteps"]!=10
                or not math.isclose(mix["shear_scale"]**2*mix["shear_energy"],mix["caption_energy"],rel_tol=1e-12)
                or not .975<norm["actual"]/norm["reference"]<1.025):
            raise ValueError("Actual fit used incompatible teacher component energies or endpoint normalization")
        measured.update(mix=mix,normalization=norm)
    return measured


def pilot(root,sources,times):
    results={}
    for family in FAMILIES:
        clean=root/"pilot"/family/"constant.json"
        old=sources/"cycle-studio-fit-seed-pilot"/(family+"-1.json")
        a,b=(check(p,75131,"constant",TWO,family,times,1) for p in (clean,old))
        if any(a[k]!=b[k] for k in ("model","data","teacher","raw","score")):
            raise ValueError("Original caption pilot failed to reproduce")
        rows={e:verify(root/"pilot"/family/(e+".json"),75131,e,TWO,family,times,1) for e in MIXED_FIELDS}
        if (any(r.get("data")!=a["data"] for r in rows.values()) or len({r["teacher"] for r in rows.values()}|{a["teacher"]})!=3
                or len({r["mix"]["shear_scale"] for r in rows.values()})!=1):
            raise ValueError("The two new teachers differ in more than mixture weighting or did not change")
        results[family]=dict(original=a,mixed=rows)
    return results


def evidence(root,choices,times):
    result={}
    for family in FAMILIES:
        models={}
        for seed in SEEDS:
            cells={}
            for e in MIXED_FIELDS:
                paths={a:files(root/family,seed,e,a) for a in ARMS_WITH_HEAD}
                rows={a:verify(p,seed,e,a,family,times,448) for a,p in paths.items()}
                audit_group(rows,paths)
                chosen=choices[family][str(seed)][e]
                for r in rows.values():
                    if "score" in r and any(r[k]!=chosen[k] for k in ("model","teacher","inputs")):
                        raise ValueError("Archived fit differs from the data used to select its architecture")
                cells[e]=dict(arms=rows,choice=chosen)
            models[str(seed)]=cells
        result[family]=models
    return result


def summarize(rows):
    families={}
    for family,models in rows.items():
        picks={e:sum(c[e]["choice"]["role"]==LOCAL for c in models.values()) for e in MIXED_FIELDS}
        scores={}
        for arm in (*ARMS_WITH_HEAD,POLICY):
            selected={s:{e:cell["arms"][cell["choice"]["role"] if arm==POLICY else arm] for e,cell in c.items()} for s,c in models.items()}
            if any("score" not in r for c in selected.values() for r in c.values()):
                scores[arm]=dict(complete=False)
                continue
            by_seed={s:fmean(r["score"] for r in c.values()) for s,c in selected.items()}
            by_task={e:fmean(c[e]["score"] for c in selected.values()) for e in MIXED_FIELDS}
            scores[arm]=dict(complete=True,mean=fmean(by_seed.values()),seeds=by_seed,tasks=by_task,
                             nominal=fmean(r["unit_score"] for c in selected.values() for r in c.values()))
        diffs={}
        if all(x["complete"] for x in scores.values()):
            policy=scores[POLICY]
            for arm in (TWO,LOCAL):
                fixed=scores[arm]
                diffs[arm]=dict(mean=policy["mean"]-fixed["mean"],wins=sum(v>fixed["seeds"][s] for s,v in policy["seeds"].items()))
            ok=(all(d["mean"]>0 and d["wins"]>=4 for d in diffs.values())
                and all(v>=scores[ARMS[0]]["tasks"][e] for e,v in policy["tasks"].items()))
        else:
            ok=False
        families[family]=dict(scores=scores,picks=picks,against_fixed=diffs,passes=ok)
    return dict(families=families,supported=all(v["passes"] for v in families.values()))


def main(root,sources):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen=read(sources/"cycle-field-predictability/protocol.json")["source"]["research/paired-transfer/field_predictability.py"]
        if digest(HERE/"field_predictability.py")!=frozen:
            raise ValueError("The previously frozen architecture selection rule changed")
        spec=dict(metric=PROTOCOL,source_selector=frozen,effects=MIXED_FIELDS,seeds=list(SEEDS),families=list(FAMILIES),
            design="Combine a full-image caption edit with a direct velocity-channel shear in the same teacher. Match the clean components' velocity RMS on the sixteen neutral training trajectories. Use direct-field fractions of 0.25 and 0.75 and the complementary caption weight. Match the combined training endpoint magnitude to the pure broad caption effect within 2.5 percent. Freeze all scales for both held-out panels. Train the shipped base, both grid-free rates and the added affine head in 448 stock updates, Studio seed 1. The previously fixed cross-fold rule chooses the original 2x or the affine fit using only training rows.",
            rule="The two mixed tasks receive equal weight. Generalization requires the training-only choice to beat each of its two fixed architectures in average calibrated score and on at least four of five paired models in BOTH families, while matching or beating the shipped base on each mixture in each family. Also report fixed 4x, nominal results, the per-mixture choices and divergences. The ten frozen models and held-out scenes have not previously seen either mixed mechanism.",
            source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"field_predictability.py",HERE/"field_predictability_screen.py",
                HERE/"effect_trials.py",HERE/"test_mixed_field_teachers.py",HERE/"neutral_field_residual_screen.py",HERE/"toy.py")})
        if (root/"protocol.json").exists() and read(root/"protocol.json")!=spec:
            raise ValueError("The mixed-field registration changed")
        save(root/"protocol.json",spec)
        times=read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        with ThreadPoolExecutor(3) as pool:
            jobs=[pool.submit(run_fit,root/"pilot"/family/(e+".json"),75131,e,TWO,family,gpu,1)
                  for family in FAMILIES for e,gpu in zip(("constant",*MIXED_FIELDS),(0,1,1),strict=True)]
            for j in jobs:
                j.result()
        save(root/"pilot.json",pilot(root,sources,times))
        choices={}
        for family in FAMILIES:
            choices[family]={}
            for seed in SEEDS:
                file=root/f"choices-{family}-{seed}.json"
                if not file.exists():
                    save(file,{e:assignment(seed,e,family) for e in MIXED_FIELDS})
                choices[family][str(seed)]=read(file)
        if (root/"assignments.json").exists() and read(root/"assignments.json")!=choices:
            raise ValueError("Frozen choices changed")
        save(root/"assignments.json",choices)
        queue=Queue()
        for seed in SEEDS:
            for e in MIXED_FIELDS:
                for family in FAMILIES:
                    for arm in ARMS_WITH_HEAD:
                        queue.put((seed,e,family,arm))
        def work(gpu):
            while True:
                try:
                    seed,e,family,arm=queue.get_nowait()
                except Empty:
                    return
                path=files(root/family,seed,e,arm)
                if arm==LOCAL:
                    fit(path,seed,e,arm,gpu,448,family=family)
                else:
                    run_fit(path,seed,e,arm,family,gpu,448)
                verify(path,seed,e,arm,family,times,448)
        with ThreadPoolExecutor(10) as pool:
            jobs=[pool.submit(work,gpu) for gpu in (0,1,1,0,1,1,0,1,1,1)]
            for j in jobs:
                j.result()
        rows=evidence(root,choices,times)
        save(root/"evidence.json",rows)
        save(root/"decision.json",summarize(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("sources",type=Path)
    args=p.parse_args()
    main(args.root,args.sources)

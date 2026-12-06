"""Use only the sixteen training teachers to choose when a neutral-field residual should be fitted."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
from queue import Empty,Queue
from statistics import fmean
from tempfile import TemporaryDirectory

import torch

from caption_layout_transfer import COSMOS, FAMILIES, SEEDS, UNET, check, files
from effect_trials import CURVED_FIELDS, FIELD_EFFECTS, MIXED_FIELDS, Scenes, bind_curved_teacher, bind_mixed_teacher, train_scale
from field_predictability import choose
from field_teacher_transfer import ARMS, checked as checked_field
from located_score import PROTOCOL
from neutral_field_residual_screen import DEVELOPMENT, LEGACY, LOCAL, TASKS, TWO, audit_group, candidate, fit
from reachability_screen import HERE, PRODUCT, read, save
from located_screen import digest
from teacher_subset import select_teachers
from toy import runtime, training_cache

POLICY="training prediction"
STAGES={"development":{COSMOS:DEVELOPMENT},"independent":{COSMOS:SEEDS[3:],UNET:SEEDS}}


@torch.inference_mode()
def assignment(seed,effect,family, *, diagnostic=None):
    model=runtime(seed,"cuda:0",family,trajectory_schedule="studio10")
    model.identity.update(protocol="multi-effect-v1")
    try:
        train=Scenes.make(seed+10000,64,model.device,effect)
        if effect in MIXED_FIELDS:
            (train,),_=bind_mixed_teacher(model,train)
        if effect in CURVED_FIELDS:
            (train,),_=bind_curved_teacher(model,train)
        scale,_,_=train_scale(model,train,effect)
        with TemporaryDirectory() as name:
            folder=Path(name)
            full,_,_=training_cache(folder/"full",model,seed+10000,teacher_id=effect,
                scene_batch=(train.x,train.tokens,train.teacher_tokens,train.group),teacher_field=train.predictor(model,1.,scale))
            cache,exposure=select_teachers(full,folder/"selected",16,train.group)
            result=choose(cache) if diagnostic is None else diagnostic(model, cache)
            if result["total_training_rows"]!=320 or exposure["family_counts"]!=[4]*4:
                raise ValueError("Different native teacher exposure")
            return dict(result,model=model.identity)
    finally:
        model.mixer.close()


def evidence(root,sources,assignments,times):
    result={}
    for stage,families in STAGES.items():
        groups={}
        for family,seeds in families.items():
            models={}
            for seed in seeds:
                effects={}
                for effect in TASKS:
                    location=("cycle-off-caption-field-teachers" if effect in FIELD_EFFECTS else
                              "cycle-caption-layout-transfer" if effect=="caption-salient" else "cycle-studio-fit-seed")
                    paths={a:files(sources/location/family,seed,effect,a) for a in ARMS}
                    affine=(sources/"cycle-neutral-field-residual" if stage=="development" else root)
                    paths[LOCAL]=files(affine/family,seed,effect,LOCAL)
                    inspect=checked_field if effect in FIELD_EFFECTS else check
                    cell={a:inspect(paths[a],seed,effect,a,family,times) for a in ARMS}
                    cell[LOCAL]=candidate(paths[LOCAL],seed,effect,LOCAL,times,448,family=family)
                    audit_group(cell,paths)
                    selected=assignments[stage][family][str(seed)][effect]
                    for row in cell.values():
                        if "score" in row and any(row[k]!=selected[k] for k in ("model","inputs","teacher")):
                            raise ValueError("The training-field choice does not match the fitted cache")
                    effects[effect]=dict(arms=cell,selection=selected)
                models[str(seed)]=effects
            groups[family]=models
        result[stage]=groups
    return result


def summarize(rows):
    all_stages={}
    for stage,families in rows.items():
        result={}
        for family,models in families.items():
            counts={effect:sum(c[effect]["selection"]["role"]==LOCAL for c in models.values()) for effect in TASKS}
            if any("score" not in r for c in models.values() for effect in c.values() for r in effect["arms"].values()):
                result[family]=dict(complete=False,affine_choices=counts)
                continue
            scores={}
            for arm in (*ARMS,LOCAL,POLICY):
                by_model,by_earlier,nominal={},{},{}
                for key,cells in models.items():
                    chosen={effect:c["arms"][c["selection"]["role"] if arm==POLICY else arm] for effect,c in cells.items()}
                    by_model[key]=fmean(v["score"] for v in chosen.values())
                    by_earlier[key]=fmean(chosen[e]["score"] for e in LEGACY)
                    nominal[key]=fmean(v["unit_score"] for v in chosen.values())
                scores[arm]=dict(mean=fmean(by_model.values()),earlier=fmean(by_earlier.values()),nominal=fmean(nominal.values()),seeds=by_model)
            selected=scores[POLICY]
            pairs={a:dict(gain=selected["mean"]-scores[a]["mean"],
                   wins=sum(v>scores[a]["seeds"][s] for s,v in selected["seeds"].items())) for a in (TWO,LOCAL)}
            needed=2 if stage=="independent" and family==COSMOS else (4 if stage=="independent" else 2)
            ok=all(v["gain"]>0 and v["wins"]>=needed for v in pairs.values()) and selected["earlier"]>=scores[TWO]["earlier"]-1
            result[family]=dict(complete=True,arms=scores,affine_choices=counts,against_fixed=pairs,passes=ok)
        all_stages[stage]=result
    return dict(stages=all_stages,supported=all(v.get("passes") for v in all_stages["independent"].values()))


def main(root,sources):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=dict(metric=PROTOCOL,tasks=list(TASKS),stages={k:{f:list(s) for f,s in v.items()} for k,v in STAGES.items()},
            design="Classify a slider before fitting. On eight of sixteen training trajectories estimate the shared affine relation between neutral velocity and the target edit; test on the other eight whole scenes, then swap. Choose the per-location affine 2x slider only if the pooled out-of-fold errors explain more than half the observed training edit energy compared with zero edit. Otherwise choose the original 2x caption slider. The affine coefficients used for this diagnostic are discarded; both actual candidate fits start fresh under stock ParticleGAN.",
            test="The original three Cosmos models are development and informed this rule. Its two omitted Cosmos models and all five U-Nets had not been fitted with the affine candidate when this was specified. Compare six existing tasks equally. Require the chosen native RAW to beat each fixed architecture in mean and on both independent Cosmos models and at least four of five U-Nets. The four earlier caption effects must remain within one point of fixed 2x in each family. Pure direct-field operators favor affine prediction by construction. This is a trained-slider selection rule on these six simulated tasks; no mixed teacher has been tested.",
            source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"field_predictability.py",HERE/"test_field_predictability.py",
                    HERE/"neutral_field_residual_screen.py",HERE/"effect_trials.py",HERE/"toy.py")})
        if (root/"protocol.json").exists() and read(root/"protocol.json")!=spec:
            raise ValueError("The registered architecture selector changed")
        save(root/"protocol.json",spec)
        choices={}
        for stage,families in STAGES.items():
            choices[stage]={}
            for family,seeds in families.items():
                choices[stage][family]={}
                for seed in seeds:
                    part=root/f"choices-{family}-{seed}.json"
                    if not part.exists():
                        save(part,{e:assignment(seed,e,family) for e in TASKS})
                    choices[stage][family][str(seed)]=read(part)
        if (root/"assignments.json").exists() and read(root/"assignments.json")!=choices:
            raise ValueError("Frozen field choices changed")
        save(root/"assignments.json",choices)
        times=read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        queue=Queue()
        for family,seeds in STAGES["independent"].items():
            for seed in seeds:
                for e in TASKS:
                    queue.put((family,seed,e))
        def worker(gpu):
            while True:
                try:
                    family,seed,e=queue.get_nowait()
                except Empty:
                    return
                path=files(root/family,seed,e,LOCAL)
                fit(path,seed,e,LOCAL,gpu,448,family=family)
                candidate(path,seed,e,LOCAL,times,448,family=family)
        with ThreadPoolExecutor(10) as pool:
            jobs=[pool.submit(worker,gpu) for gpu in (0,1,1,0,1,1,0,1,1,1)]
            for job in jobs:
                job.result()
        rows=evidence(root,sources,choices,times)
        save(root/"evidence.json",rows)
        save(root/"decision.json",summarize(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("sources",type=Path)
    args=p.parse_args()
    main(args.root,args.sources)

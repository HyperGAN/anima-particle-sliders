"""Compare stock checkpoint edits with the same signed native-field statistic used on real Anima."""
import argparse
import hashlib
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
import time

import torch
from early_field_fits import ARMS, DEV, EFFECTS, FULL
from effect_trials import Scenes, train_scale
from lumen_studio.particles import ParticleAdapter
from portable_critic_screen import check_pair, receipt
from reachability_screen import read, save
from toy import TIMES, VARIATION, runtime, training_cache, trajectory


def fields(rt, data, scale, count, cache=None):
    target = data.predictor(rt, 1., scale)
    neutral_path, _ = trajectory(rt, data.x, data.tokens)
    teacher_path, _ = trajectory(rt, data.x, data.tokens, predict=target)
    positions = (torch.arange(count, device=rt.device)*7+3)%(2*len(TIMES))
    batches = []
    for path_index, path in enumerate((neutral_path, teacher_path)):
        for time_index, (x, _) in enumerate(path):
            position = path_index*len(TIMES)+time_index
            indices = (positions==position).nonzero().flatten()
            t = TIMES[time_index]
            off = rt.predict(x,t,data.tokens)[indices]
            teacher = target(x,t,data.tokens)[indices]
            if cache is not None:
                for j,i in enumerate(indices.tolist()):
                    row = cache[i*(2*len(TIMES))+position]
                    if (row["timestep"]!=t or not torch.equal(row["latent"],x[i:i+1].cpu()) or
                            not torch.equal(row["neutral"],off[j:j+1].cpu()) or
                            not torch.equal(row["positive"],teacher[j:j+1].cpu())):
                        raise ValueError("Native field or latent differs from the frozen teacher cache")
            batches.append((x,t,indices,off,teacher-off))
    return batches


def measure(rt, data, batches, dose):
    actual_energy = teacher_energy = product = 0.
    count = 0
    with rt.mixer.scales({VARIATION:dose}):
        for x,t,indices,off,goal in batches:
            actual = (rt.predict(x,t,data.tokens)[indices]-off).double()
            goal = goal.double()
            actual_energy += actual.square().sum().item()
            teacher_energy += goal.square().sum().item()
            product += (actual*goal).sum().item()
            count += len(indices)
    if teacher_energy <= 0:
        raise ValueError("Unmeasurable teacher")
    return dict(scenes=count, teacher_energy=teacher_energy, actual_energy=actual_energy, dot_teacher=product,
                teacher_projection=product/teacher_energy, rms_relative_to_teacher=(actual_energy/teacher_energy)**.5,
                alignment_with_teacher=product/(actual_energy*teacher_energy)**.5 if actual_energy else None)


@torch.no_grad()
def case(paths, s, e, step, device):
    refs = {a:receipt(p,s,e,a,steps=step) for a,p in paths.items()}
    check_pair(refs)
    if any("score" not in ref for ref in refs.values()):
        return dict(seed=s,effect=e,step=step,refs=refs,diverged=True)
    rt=runtime(s,device)
    rt.identity=dict(rt.identity,protocol="multi-effect-v1")
    try:
        train,cal,test=(Scenes.make(s+offset,count,rt.device,e) for offset,count in ((10000,64),(20000,64),(30000,128)))
        sha=hashlib.sha256()
        for scene in (train,cal,test):
            for tensor in (scene.x,scene.tokens,scene.mask,scene.gate):
                sha.update(tensor.cpu().numpy().tobytes())
        scale,_,_=train_scale(rt,train,e)
        with TemporaryDirectory() as tmp:
            cache,_,_=training_cache(Path(tmp)/"teachers",rt,s+10000,teacher_id=e,
                    scene_batch=(train.x,train.tokens,train.tokens+train.shift,train.group),
                    teacher_field=train.predictor(rt,1.,scale))
            for ref in refs.values():
                if (ref["model"]!=rt.identity or ref["data"]!=sha.hexdigest()
                        or ref["teacher"]!=cache.index["fingerprint"] or ref["inputs"]!=cache.index["input_fingerprint"]):
                    raise ValueError("The native backbone, scenes or cached fields differ")
            train_fields=fields(rt,train,scale,16,cache)
        held_fields=fields(rt,test,scale,len(test.x))
        result={}
        for arm,path in paths.items():
            raw=path.with_suffix(".weights")/"raw.safetensors"
            adapter=ParticleAdapter.for_export(rt.transformer,raw).to(rt.device)
            adapter.load_export(raw,model_identity=rt.identity)
            rt.mixer.add(VARIATION,adapter)
            result[arm]={label:{str(d):measure(rt,data,batches,d) for d in (.5,1.)}
                         for label,data,batches in (("training",train,train_fields),("heldout",test,held_fields))}
            rt.mixer.close()
        return dict(seed=s,effect=e,step=step,refs=refs,arms=result)
    finally:
        rt.mixer.close()


def summarize(rows):
    def values(arm,split,dose):
        if any(r.get("diverged") for r in rows):
            return None
        return fmean(r["arms"][arm][split][dose]["teacher_projection"] for r in rows)
    return {arm:{split:{d:values(arm,split,d) for d in ("0.5","1.0")} for split in ("training","heldout")} for arm in ARMS}


def main(folder, base, full, step, device):
    rows=[]
    for seed in DEV:
        for effect in EFFECTS:
            sources={a:folder if step==48 else (full if a==FULL else base) for a in ARMS}
            paths={a:d/effect/a/f"{seed}.json" for a,d in sources.items()}
            for path in paths.values():
                while not (path.exists() or path.with_suffix(".diverged.json").exists()):
                    time.sleep(15)
            result=case(paths,seed,effect,step,device)
            if step==448:
                earlier=folder/f"native-48-{seed}-{effect}.json"
                while not earlier.exists():
                    time.sleep(15)
                old=read(earlier)
                for arm in ARMS:
                    a,b=old["refs"][arm],result["refs"][arm]
                    if "score" in a and "score" in b and any(a[k]!=b[k] for k in
                            ("data","teacher","inputs","model","generator_parameters","critic_parameters","sigma")):
                        raise ValueError("The early and late fits have different initialization or fields")
            save(folder/f"native-{step}-{seed}-{effect}.json",result)
            rows.append(result)
    save(folder/f"native-{step}.json",dict(rows=rows,mean=summarize(rows),step=step))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("output","baseline","full"):
        p.add_argument(name,type=Path)
    p.add_argument("--step",required=True,type=int,choices=(48,448))
    p.add_argument("--device",default="cuda")
    args=p.parse_args()
    main(args.output.resolve(),args.baseline.resolve(),args.full.resolve(),args.step,args.device)

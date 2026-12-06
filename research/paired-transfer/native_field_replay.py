"""Compare a single caption forward with a saved Studio slider on frozen training fields."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

import torch
from lumen_studio.backends.anima import TurboRuntime
from lumen_studio.cache import TargetCache
from lumen_studio.contracts import atomic_json, digest, file_hash
from lumen_studio.particles import ParticleAdapter
from lumen_studio.response_noise import PROFILE

def read(path):
    return json.loads(path.read_bytes())


def energy(a):
    return a.double().square().sum().item()


def dot(a,b):
    return (a.double()*b.double()).sum().item()


@torch.inference_mode()
def main(root, raw, model_dir, output, device):
    raw = raw.resolve()
    if not raw.is_relative_to((root/"rates").resolve()):
        raise ValueError("Checkpoint does not belong to the selected Studio run")
    side = read(raw.with_suffix(".scoped.json"))
    step = side["completed_steps"]
    if raw.name != f"RAW{step:06}.safetensors":
        raise ValueError("Checkpoint filename disagrees with its native receipt")
    targets = (root/"targets").resolve()
    frozen = read(targets.parent/"prepared.json")
    binding = read(root/"comparison.json")["inputs_sha256"]
    if (side["native_RAW_sha256"]!=file_hash(raw) or
            side["options"]["generator_profile"]!=PROFILE or digest(frozen)!=binding or
            file_hash(targets/"index.json")!=frozen["files"]["targets/index.json"]):
        raise ValueError("Unexpected Studio inputs or checkpoint")
    cache = TargetCache(targets,verify=True,max_shards=1)
    if cache.index["identity"]["split"]!="train" or not cache.index["shards"]:
        raise ValueError("Expected frozen training teachers")
    rt = TurboRuntime(model_dir,device=device,verify=True)
    try:
        if rt.identity!=side["model_identity"]:
            raise ValueError("Live runtime identity differs from the fitted model")
        adapter = ParticleAdapter.for_export(rt.transformer,raw).to(rt.device)
        adapter.load_export(raw,model_identity=rt.identity)
        variation="frozen-iris-check"
        rt.mixer.add(variation,adapter)
        rows=[]
        offset=0
        for i,shard in enumerate(cache.index["shards"]):
            # Sample the same fixed position rotation as the product's cache-admission check.
            record=cache[offset+(i*7+3)%shard["count"]]
            offset+=shard["count"]
            x,caption,t=record["latent"].to(rt.device),record["embedding"].to(rt.device),record["timestep"]
            with rt.mixer.scales({}):
                off=rt.predict(x,t,caption)
            if not torch.equal(off.cpu(),record["neutral"]):
                raise ValueError("Native OFF differs from the frozen teacher field")
            goal=record["positive"].to(off)-off
            delta,grid=adapter.spatial(caption,off.shape[-2:],adapter.branches[0],adapter.particles)
            gain=grid.mean().item()
            for dose in (.5,1.):
                with rt.mixer.scales({variation:dose}):
                    native=rt.predict(x,t,caption)
                with rt.mixer.scales({}):
                    unscaled=rt.predict(x,t,caption.float()+dose*delta)
                    folded=rt.predict(x,t,caption.float()+(dose*gain)*delta)
                rebuilt=(off+grid*(unscaled-off)).to(rt.dtype).float()
                if not torch.equal(rebuilt,native):
                    raise ValueError("Independent reconstruction differs from the product mix")
                edit=native-off
                uniform=(off+gain*(unscaled-off)).to(rt.dtype).float()
                for method,other in (("uniform_two_pass",uniform-off),("folded",folded-off),("unscaled",unscaled-off)):
                    rows.append(dict(teacher=i, timestep=float(t),trajectory=record["trajectory"],
                                     position=record["position"],dose=dose,method=method,gain=gain,
                                     native_energy=energy(edit),candidate_energy=energy(other),teacher_energy=energy(goal),
                                     error_energy=energy(other-edit),dot_native=dot(other,edit),
                                     native_dot_teacher=dot(edit,goal),candidate_dot_teacher=dot(other,goal)))
        def summarize(selected):
            def total(key):return sum(r[key] for r in selected)
            native, other, teacher = map(total,("native_energy","candidate_energy","teacher_energy"))
            if min(native,other,teacher)<=0:
                raise ValueError("A required field direction is unmeasurable")
            return dict(rows=len(selected),error_over_native_rms=math.sqrt(total("error_energy")/native),
                        error_over_teacher_rms=math.sqrt(total("error_energy")/teacher),
                        alignment_with_native=total("dot_native")/math.sqrt(native*other),
                        rms_ratio=math.sqrt(other/native),native_teacher_projection=total("native_dot_teacher")/teacher,
                        candidate_teacher_projection=total("candidate_dot_teacher")/teacher,
                        mean_gain=fmean(r["gain"] for r in selected))
        summary={d:{m:summarize([r for r in rows if r["dose"]==d and r["method"]==m]) for m in ("uniform_two_pass","folded","unscaled")}
                 for d in (.5,1.)}
        atomic_json(output,dict(job=root.name,step=step,checkpoint=side["native_RAW_sha256"],inputs=binding,model=rt.identity,
                    rows=rows,summary=summary,source_sha256=file_hash(Path(__file__)),
                    scope="One frozen native field per training teacher, half and full positive strength. Independent check against exact Studio OFF and ON. No fitting, image rendering or judge calls."))
    finally:
        rt.mixer.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path,help="Studio comparison run directory")
    p.add_argument("raw",type=Path,help="Native RAW inside this run")
    p.add_argument("model_dir",type=Path,help="Pinned local Anima Turbo model")
    p.add_argument("output",type=Path)
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    main(a.run,a.raw,a.model_dir,a.output,a.device)

"""Measure the native effect along the full training teacher direction at matched updates."""
import argparse
from pathlib import Path

import torch
from lumen_studio.backends.anima import TurboRuntime
from lumen_studio.cache import TargetCache
from lumen_studio.contracts import atomic_json, digest, file_hash
from lumen_studio.particles import ParticleAdapter
from lumen_studio.response_noise import PROFILE
from native_field_replay import dot, energy, read


def checkpoint(raw, role):
    raw = raw.resolve()
    if raw.parents[1].name != "attempts" or raw.parents[3].name != "rates":
        raise ValueError("Expected a native Studio rate checkpoint")
    root = raw.parents[4]
    side = read(raw.with_suffix(".scoped.json"))
    options = side["options"]
    if (raw.name != f"RAW{side['completed_steps']:06}.safetensors" or file_hash(raw) != side["native_RAW_sha256"]
            or options["architecture"] != "anima-v2" or options.get("generator_profile") != (PROFILE if role == "challenger" else None)):
        raise ValueError("Unexpected checkpoint or product arm")
    if options["geometry"]["critic"] != ("per-site-quadratic" if role == "challenger" else "paired-form-mlp"):
        raise ValueError("Unexpected fitted critic")
    target = (root / "targets").resolve()
    frozen = read(target.parent / "prepared.json")
    binding = read(root / "comparison.json")["inputs_sha256"]
    if digest(frozen) != binding or frozen["files"]["targets/index.json"] != file_hash(target / "index.json"):
        raise ValueError("Frozen input binding differs")
    shared = dict(step=side["completed_steps"], model=side["model_identity"], rate=raw.parents[2].name,
                  inputs=binding, cache=side["cache_identity"]["index"]["fingerprint"],
                  options={k:options[k] for k in ("learning_rates", "total_steps", "batch_size", "seed", "preset", "ema_decay", "response_scale")})
    return shared, target, dict(job=root.name, sha256=side["native_RAW_sha256"], sigma=options["sigma"])


def summary(rows):
    target = sum(r["teacher_energy"] for r in rows)
    actual = sum(r["actual_energy"] for r in rows)
    prod = sum(r["dot_teacher"] for r in rows)
    if target <= 0:
        raise ValueError("No teacher transition to measure")
    return dict(rows=len(rows), teacher_projection=prod/target, rms_relative_to_teacher=(actual/target)**.5,
                alignment_with_teacher=prod/(actual*target)**.5 if actual else None)


@torch.inference_mode()
def measure(base, challenger, model_dir, output, device):
    info = {k:checkpoint(p,k) for k,p in (("base",base),("challenger",challenger))}
    shared,target,_ = info["base"]
    if shared != info["challenger"][0] or target != info["challenger"][1]:
        raise ValueError("Both arms must share the frozen model, data, seed, learning rate and update")
    cache = TargetCache(target,verify=True,max_shards=1)
    if cache.index["identity"]["split"] != "train" or cache.index["fingerprint"] != shared["cache"]:
        raise ValueError("Source fields differ from the recorded training cache")
    rt = TurboRuntime(model_dir, device=device, verify=True)
    try:
        if shared["model"] != rt.identity:
            raise ValueError("Frozen runtime identity differs")
        rows = []
        for arm,raw in (("base",base),("challenger",challenger)):
            adapter = ParticleAdapter.for_export(rt.transformer,raw).to(rt.device)
            adapter.load_export(raw,model_identity=rt.identity)
            rt.mixer.add(arm,adapter)
            offset = 0
            for i,shard in enumerate(cache.index["shards"]):
                row = cache[offset + (i*7+3)%shard["count"]]
                offset += shard["count"]
                x,caption,t = row["latent"].to(rt.device),row["embedding"].to(rt.device),row["timestep"]
                with rt.mixer.scales({}):
                    off = rt.predict(x,t,caption)
                if not torch.equal(off.cpu(),row["neutral"]):
                    raise ValueError("Native OFF differs from the frozen cache")
                goal = row["positive"].to(off)-off
                for dose in (.5,1.):
                    with rt.mixer.scales({arm:dose}):
                        edit = rt.predict(x,t,caption)-off
                    rows.append(dict(arm=arm,teacher=i,dose=dose,timestep=float(t),trajectory=row["trajectory"],
                                     position=row["position"],teacher_energy=energy(goal),actual_energy=energy(edit),
                                     dot_teacher=dot(edit,goal)))
            rt.mixer.close()
        measured = {arm:{str(d):summary([r for r in rows if r["arm"]==arm and r["dose"]==d]) for d in (.5,1.)}
                    for arm in info}
        for dose in (.5,1.):
            lhs, rhs = ([r for r in rows if r["arm"]==arm and r["dose"]==dose] for arm in ("base","challenger"))
            if not all(all(a[k]==b[k] for k in ("teacher","timestep","trajectory","position","teacher_energy"))
                       for a,b in zip(lhs,rhs,strict=True)):
                raise ValueError("Teacher positions differ between arms")
        atomic_json(output, dict(shared=shared, checkpoints={k:v[2] for k,v in info.items()},
                    rows=rows, summary=measured, source_sha256=file_hash(Path(__file__)),
                    scope="Training fields only. The full teacher edit defines projection 1 and OFF defines 0. "
                          "Half strength measures progress toward the full teacher. Each teacher contributes one native latent."))
    finally:
        rt.mixer.close()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("base_raw","challenger_raw","model_dir","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--device",default="cuda:0")
    a=parser.parse_args()
    measure(a.base_raw,a.challenger_raw,a.model_dir,a.output,a.device)

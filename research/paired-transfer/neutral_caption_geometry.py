"""Estimate caption response geometry from neutral training inputs and test it at native doses."""
import argparse
import fcntl
from pathlib import Path

import torch

from located_screen import digest
from reachability_screen import HERE, read, save
from toy import TIMES, runtime, scenes, trajectory

SEEDS = (46301, 46411)
DAMPING = .01
N_DIRECTIONS = 32


def neutral_paths(rt, neutral_x, caption):
    with torch.no_grad():
        states, _ = trajectory(rt, neutral_x, caption)
    return [latent for latent, _ in states]


def gram(rt32, paths, caption):
    size = caption.shape[1:].numel()
    result = torch.zeros(size, size, dtype=torch.float64)
    elements = 0
    for ts, latent in zip(TIMES, paths):
        for x, c in zip(latent.split(8), caption.split(8)):
            inputs = c.float().detach().requires_grad_(True)
            field = rt32.predict(x.float(), ts, inputs).flatten(1)
            # Each scene has an independent response, so one VJP column covers the entire batch.
            derivatives = [torch.autograd.grad(field[:, j].sum(), inputs,
                retain_graph=j+1 < field.shape[1])[0].flatten(1) for j in range(field.shape[1])]
            J = torch.stack(derivatives, 1).reshape(-1, size).double()
            result += J.T @ J
            elements += len(J)
    result /= elements
    if not torch.isfinite(result).all() or result.trace() <= 0:
        raise ValueError("Neutral derivative Gram has no measurable response")
    return result


def build_maps(G, seed):
    n = len(G)
    normalized = G / (G.trace()/n)
    eigen, vectors = torch.linalg.eigh(normalized)
    if eigen[0] < -1e-8:
        raise ValueError("Neutral derivative Gram is indefinite")
    inv = (eigen.clamp_min(0) + DAMPING).rsqrt()
    gen = torch.Generator().manual_seed(seed + 781413)
    random, r = torch.linalg.qr(torch.randn(n,n,dtype=torch.float64,generator=gen))
    random *= r.diag().sign()
    matrices = {"identity": torch.eye(n,dtype=torch.float64),
        "neutral": (vectors*inv) @ vectors.T, "misoriented": (random*inv) @ random.T,
        "diagonal": (normalized.diag()+DAMPING).rsqrt().diag()}
    torch.testing.assert_close(torch.linalg.eigvalsh(matrices["neutral"]),torch.linalg.eigvalsh(matrices["misoriented"]))
    return matrices, eigen


def local_norms(directions, G):
    return ((directions @ G) * directions).sum(1).clamp_min(0).sqrt()


@torch.no_grad()
def native_response(rt, paths, caption, directions, factor):
    """Return RMS by direction and scene across held-fixed neutral latents, all four native times."""
    rows = []
    neutral = [rt.predict(x,t,caption) for x,t in zip(paths,TIMES)]
    for group in directions.float().split(8):
        edited = (caption[None] + factor*group.reshape(-1,1,*caption.shape[1:])).flatten(0,1)
        energy = 0.
        for x,t,off in zip(paths,TIMES,neutral):
            shape = (len(group),len(caption),*off.shape[1:])
            on = rt.predict(x.repeat(len(group),1,1,1,1),t,edited).reshape(shape)
            energy += (on-off[None]).double().flatten(2).square().mean(2)
        rows.append((energy / len(TIMES)).sqrt())
    return torch.cat(rows)


def cv(tensor):
    return (tensor.std(unbiased=False)/tensor.mean().clamp_min(1e-15)).item()


def matching_dose(rt, paths, caption, directions, radius, reference, identity):
    target = reference.square().mean().sqrt().item()
    def value(factor):
        return native_response(rt,paths,caption,directions,factor).square().mean().sqrt().item()
    if identity:
        return radius, target, True
    hi = radius
    while value(hi) < target and hi < 16*radius:
        hi *= 2
    if value(hi) < target:
        return hi, value(hi), False
    lo = 0.
    for _ in range(12):
        middle = (lo+hi)/2
        if value(middle)<target: lo=middle
        else: hi=middle
    options=[(v,value(v)) for v in (lo,hi)]
    best,error=min(options,key=lambda pair:abs(pair[1]-target))
    return best,error,abs(error/target-1)<.02


def run(seed,folder):
    rt=runtime(seed,"cpu"); linear=runtime(seed,"cpu")
    linear.transformer.float(); linear.dtype=torch.float32
    try:
        # Only the latent and unedited caption enter this diagnostic.
        x,c,*_=scenes(seed+10000,64,"cpu")
        paths=neutral_paths(rt,x,c)
        G=gram(linear,[p[:32] for p in paths],c[:32])
        held_G=gram(linear,[p[48:] for p in paths],c[48:])
        bases,eigen=build_maps(G,seed)
        generator=torch.Generator().manual_seed(731719)
        u=torch.nn.functional.normalize(torch.randn(N_DIRECTIONS,len(G),dtype=torch.float64,generator=generator),dim=1)
        base_local=local_norms(u,G).square().mean().sqrt()
        transformed={}
        for k,b in bases.items():
            raw=u @ b.T
            gain=base_local / local_norms(raw,G).square().mean().sqrt()
            transformed[k]=(raw*gain,gain.item())
        cp,hp=[p[32:48] for p in paths],[p[48:] for p in paths]
        radius=3.7
        ref=native_response(rt,cp,c[32:48],u,radius)
        outcomes={}
        for k,(v,g) in transformed.items():
            local=local_norms(v,held_G)
            scalar,rms,match=matching_dose(rt,cp,c[32:48],v,radius,ref,k=="identity")
            actual=native_response(rt,hp,c[48:],v,scalar)
            direction_rms=actual.square().mean(1).sqrt()
            outcomes[k]=dict(tangent_cv=cv(local),tangent_rms=local.square().mean().sqrt().item(),
                finite_cv=cv(direction_rms),finite_rms=actual.square().mean().sqrt().item(),
                scene_cv=actual.square().mean(0).sqrt().std(unbiased=False).div(actual.square().mean(0).sqrt().mean()).item(),
                mean_within_direction_scene_cv=(actual.std(1,unbiased=False)/actual.mean(1)).mean().item(),
                finite_scalar=scalar,finite_target_rms=rms,calibration_matched=match,linear_gain=g,
                finite_caption_norm_median=(scalar*v.norm(dim=1)).median().item())
        gate=all(r["calibration_matched"] for r in outcomes.values()) and all(
            outcomes["neutral"]["finite_cv"]<=.7*outcomes[k]["finite_cv"] for k in ("identity","misoriented"))
        # The matrices are small enough to archive as exact double-precision JSON arrays.
        save(folder/f"neutral-{seed}.json",dict(seed=seed,normalized_gram_eigen=eigen.tolist(),
            gram_trace=G.trace().item(),bases={k:v.tolist() for k,v in bases.items()},
            metrics=outcomes,finite_gate=gate,held_neutral_count=16,train_neutral_count=32,calibration_neutral_count=16))
        print(seed,{k:round(r["finite_cv"],4) for k,r in outcomes.items()},gate,flush=True)
    finally:
        rt.mixer.close();linear.mixer.close()


def main(folder):
    lock=(folder/"run.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    receipt=read(folder/"neon/receipt.json")
    assert receipt["reported_model"]=="google/gemini-4-neon" and digest(folder/"neon/answer.md")==receipt["answer_sha256"]
    spec=dict(diagnostic=True,seeds=list(SEEDS),damping=DAMPING,neutral_split=[32,16,16],directions=N_DIRECTIONS,
        finite_radius=3.7,neon=receipt["answer_sha256"],source=digest(Path(__file__)),toy=digest(HERE/"toy.py"),
        comparison="Neutral/diagonal/rotated/identity. Estimate derivatives of native frozen weights promoted to FP32 on "
        "the neutral training trajectory. Match pooled tangent length on 32 scenes, finite native BF16 response RMS on "
        "16 other scenes. Use 16 disjoint neutral scenes to measure CV across fixed random directions at matched RMS. "
        "Finite CV reduction >=30% against identity and isospectral rotation on both backbones gates the 50-step "
        "actual-stock-optimizer preflight. These neutral-only measurements cannot qualify a model.")
    p=folder/"protocol.json"
    if p.exists() and read(p)!=spec:raise ValueError("Physical caption preflight changed")
    save(p,spec)
    if (folder/"decision.json").exists():return
    for s in SEEDS:
        if not (folder/f"neutral-{s}.json").exists():run(s,folder)
    rows={s:read(folder/f"neutral-{s}.json") for s in SEEDS}
    save(folder/"decision.json",dict(diagnostic=True,solved=False,promoted=None,optimizer_gate=all(r["finite_gate"] for r in rows.values()),
         outcomes={s:r["metrics"] for s,r in rows.items()},evidence={s:digest(folder/f"neutral-{s}.json") for s in SEEDS}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path)
    main(p.parse_args().folder.resolve())

"""Measure how much native edit a fixed caption basis spans before any generator step."""
import argparse
from pathlib import Path
import json

import torch
from effect_trials import Scenes,train_scale
from located_screen import digest
from toy import runtime, trajectory, atomic_json
from lumen_studio.tangent_basis import COUNT,DOSE,BASIS_SEED,directions

SEEDS=(53113,53201)
EFFECTS=("constant","context","quadrant")


def projection(basis, truth):
    n, k, ch, t, h, w = basis.shape
    b = basis.double().permute(0,3,4,5,2,1).reshape(n,t*h*w,ch,k)
    y = truth.double().permute(0,2,3,4,1).reshape(n,t*h*w,ch,1)
    def energy(matrix,target):
        # torch's CPU SVD handles rank-deficient spatial or channel blocks.
        coeff = torch.linalg.pinv(matrix,rtol=1e-9) @ target
        return (matrix@coeff).square().sum().item()
    local = energy(b,y)
    tied = energy(b.reshape(n,-1,k),y.reshape(n,-1,1))
    return dict(per_site=local, tied=tied, total=y.square().sum().item(),jacobian_norm=b.norm().item())


@torch.no_grad()
def case(seed,effect):
    rt=runtime(seed,"cpu")
    try:
        train=Scenes.make(seed+10000,64,rt.device,effect)
        scale,*_=train_scale(rt,train,effect)
        cal=Scenes.make(seed+20000,64,rt.device,effect)
        editor=cal.predictor(rt,1.,scale)
        native,_=trajectory(rt,cal.x,cal.tokens)
        edited,_=trajectory(rt,cal.x,cal.tokens,predict=editor)
        from toy import TIMES
        results=[]
        for states in (native,edited):
            for tick,(x,_) in zip(TIMES,states,strict=True):
                off=rt.predict(x,tick,cal.tokens)
                target=editor(x,tick,cal.tokens)
                basis=torch.stack([rt.predict(x,tick,cal.tokens+DOSE*u)-off for u in directions()],1)
                results.append(projection(basis,target-off))
        denominator=sum(r["total"] for r in results)
        return dict(seed=seed,effect=effect,rows=results,
                    energy_capture=sum(r["per_site"] for r in results)/denominator,
                    tied_capture=sum(r["tied"] for r in results)/denominator,
                    jacobian_nonzero_in_all_rows=all(r["jacobian_norm"]>0 for r in results))
    finally:
        rt.mixer.close()


def main(folder):
    folder.mkdir(parents=True,exist_ok=True)
    here=Path(__file__).resolve().parent
    spec=dict(seeds=list(SEEDS),effects=list(EFFECTS),split="64 calibration scenes only; 8 rows per scene",
              basis_seed=BASIS_SEED, count=COUNT,dose=DOSE,neon=digest(folder/"neon/answer.md"),
              gate="All two development backbones × three effects capture >=25% residual energy using independent per-site least squares, and nonzero Jacobian norm for every native trajectory/timestep stratum.",
              source={p.name:digest(p) for p in (Path(__file__),here.parents[1]/"lumen_studio/tangent_basis.py",here/"effect_trials.py",here/"toy.py")})
    proto=folder/"protocol.json"
    if proto.exists() and json.loads(proto.read_text())!=spec:raise ValueError("Different spatial-basis protocol")
    atomic_json(proto,spec)
    data=[]
    for seed in SEEDS:
        for effect in EFFECTS:
            dest=folder/f"{seed}-{effect}.json"
            if not dest.exists():atomic_json(dest,case(seed,effect))
            result=json.loads(dest.read_text());data.append(result)
            print(seed,effect,result["energy_capture"],result["tied_capture"],flush=True)
    passes=all(r["energy_capture"]>=.25 and r["jacobian_nonzero_in_all_rows"] for r in data)
    atomic_json(folder/"decision.json",dict(diagnostic=True,eligible_to_train=passes,rows=data,solved=False,promoted=None))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);main(p.parse_args().folder.resolve())

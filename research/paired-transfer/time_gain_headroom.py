"""Estimate whether a portable, timestep-dependent scalar can improve a frozen trained adapter."""
import argparse
import hashlib
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import torch

from effect_trials import Scenes, train_scale
from generator_rate_screen import DEV, EFFECTS
from located_score import pair_score, references
from lumen_studio.particles import ParticleAdapter
from reachability_screen import HERE, PRODUCT, read, save
from studio_trajectory_screen import checked_fit
from teacher_subset import select_teachers
from toy import GAINS, VARIATION, runtime, training_cache, trajectory

DIALS=(*GAINS,6.,7.,8.,9.,10.)
LIMITS=(.25,4.)


def coefficients(observations):
    """Box-constrained two-parameter least squares; endpoints interpolate at t / 1000."""
    times=torch.tensor([r["time"]/1000 for r in observations],dtype=torch.float64)
    design=torch.stack((1-times,times),dim=1)
    xx=torch.tensor([r["squared_generated"] for r in observations],dtype=torch.float64)
    xy=torch.tensor([r["dot_teacher"] for r in observations],dtype=torch.float64)
    gram=design.T@(xx[:,None]*design)
    target=design.T@xy
    if not bool(torch.isfinite(gram).all()) or torch.linalg.eigvalsh(gram).min()<=0:
        raise ValueError("Timestep amplitude is not identifiable from training fields")
    lo,hi=LIMITS
    constant=float((xy.sum()/xx.sum()).clamp(lo,hi))
    candidates=[torch.full((2,),constant,dtype=torch.float64)]
    both=torch.linalg.solve(gram,target)
    if bool(((both>=lo)&(both<=hi)).all()):
        candidates.append(both)
    for j in (0,1):
        k=1-j
        for boundary in LIMITS:
            pair=torch.zeros(2,dtype=torch.float64)
            pair[j]=boundary
            pair[k]=((target[k]-gram[k,j]*boundary)/gram[k,k]).clamp(lo,hi)
            candidates.append(pair)
    best=min(candidates,key=lambda p:float(p@gram@p-2*(p@target)))
    return {"original":[1.,1.],"constant":[constant,constant],"affine":best.tolist()}


def make_cache(folder,rt,train,seed,effect,scale):
    source,_,_=training_cache(folder/"complete",rt,seed+10000,teacher_id=effect,
          scene_batch=(train.x,train.tokens,train.tokens+train.shift,train.group),teacher_field=train.predictor(rt,1.,scale))
    cache,_=select_teachers(source,folder/"exposed",16,train.group)
    cache.max_shards=16
    return cache


def observe(rt,adapter,cache):
    by_position=[]
    for pos,t in enumerate(rt.teacher_times):
        records=[cache[i*20+j+pos] for i in range(16) for j in (0,10)]
        if any(r["timestep"]!=t for r in records):
            raise ValueError("Reconstructed training row has a different timestep")
        x,c,ref,neutral=(torch.cat([r[k] for r in records]).to(rt.device) for k in ("latent","embedding","positive","neutral"))
        with rt.mixer.scales({}):
            base=rt.predict(x,t,c)
            edit,gain=adapter.field_blend(c.float(),adapter.branches[0],adapter.particles)
            moved=rt.predict(x,t,c.float()+edit)
            direction=gain*(moved-base)
        with rt.mixer.scales({VARIATION:1.}):
            native=rt.predict(x,t,c)
        torch.testing.assert_close((base+direction).to(rt.dtype).float(),native,rtol=0,atol=0)
        # Both cached response fields were observed on the same latent.
        delta=(ref.double()-neutral.double())
        g=direction.double()
        by_position.append(dict(time=t,rows=len(records),squared_generated=float(g.square().sum()),
                                dot_teacher=float((g*delta).sum()),squared_teacher=float(delta.square().sum())))
    return by_position


def evaluate(rt,adapter,panels,coefs):
    a,b=coefs
    results={}
    for split,(data,panel,reference) in panels.items():
        predictions={}
        def predict_at(dial):
            if dial in predictions:
                return predictions[dial]
            multiplier=1.
            def rescale(_module,_args,out):
                displacement,gain=out
                return displacement,gain*multiplier
            def field(x,t,c):
                nonlocal multiplier
                z=float(t)/1000.
                multiplier=(1-z)*a+z*b
                return rt.predict(x,t,c)
            with adapter.field_blend.register_forward_hook(rescale),rt.mixer.scales({VARIATION:dial}):
                _,result=trajectory(rt,data.x,data.tokens,predict=field)
            predictions[dial]=result
            return result
        def score(dial):
            return pair_score(panel,reference,data.mask,predict_at(dial/2),predict_at(dial))["score"]
        if split=="calibration":
            curve={d:score(d) for d in DIALS}
            dial=max(DIALS,key=lambda x:(curve[x],-x))
            results.update(dial=dial,calibration=curve[dial])
        else:
            results.update(score=score(results["dial"]),nominal=score(1.))
    return results


@torch.inference_mode()
def replay(source,seed,effect,device,times,stage="development"):
    path=source/stage/effect/"scalar-2x"/f"{seed}.json"
    receipt=checked_fit(path,seed,effect,"scalar-2x",times)
    if "score" not in receipt:
        return dict(receipt=receipt,status="diverged")
    original=read(path)
    rt=runtime(seed,device,trajectory_schedule="studio10")
    rt.identity=dict(rt.identity,protocol="multi-effect-v1")
    if rt.identity!=receipt["model"]:
        raise ValueError("Frozen model differs")
    try:
        train,cal,held=(Scenes.make(seed+offset,n,rt.device,effect) for offset,n in ((10000,64),(20000,64),(30000,128)))
        h=hashlib.sha256()
        for data in (train,cal,held):
            for value in (data.x,data.tokens,data.mask,data.gate):
                h.update(value.cpu().numpy().tobytes())
        scale,*_=train_scale(rt,train,effect)
        if h.hexdigest()!=receipt["data"] or scale!=original["train_norm"]["scale"]:
            raise ValueError("Toy scene fixtures or simulated teacher changed")
        with TemporaryDirectory() as tmp:
            cache=make_cache(Path(tmp),rt,train,seed,effect,scale)
            if cache.index["fingerprint"]!=receipt["teacher"] or len(cache)!=320:
                raise ValueError("Reconstructed training fields differ from the archived RAW binding")
            raw=path.with_suffix(".weights")/"raw.safetensors"
            adapter=ParticleAdapter.for_export(rt.transformer,raw).to(rt.device)
            adapter.load_export(raw,model_identity=rt.identity)
            rt.mixer.add(VARIATION,adapter)
            observations=observe(rt,adapter,cache)
        coefs=coefficients(observations)
        panels={}
        for name,data in (("calibration",cal),("held",held)):
            panel=data.panel(rt,scale)
            panels[name]=(data,panel,references(rt,data,scale,panel))
        scores={name:evaluate(rt,adapter,panels,p) for name,p in coefs.items()}
        orig=scores["original"]
        if (orig["dial"]!=original["selected"]["strength"] or abs(orig["score"]-receipt["score"])>1e-6
                or abs(orig["nominal"]-receipt["unit_score"])>1e-6):
            raise ValueError("The unchanged RAW failed exact calibrated/nominal score replay")
        return dict(status="measured",receipt=receipt,train_observations=observations,coefficients=coefs,scores=scores)
    finally:
        rt.mixer.close()


def summary(rows):
    if any(r["status"]!="measured" for cells in rows.values() for r in cells.values()):
        return dict(complete=False,advance=False)
    modes=("original","constant","affine")
    means={m:fmean(r["scores"][m]["score"] for cells in rows.values() for r in cells.values()) for m in modes}
    unit={m:fmean(r["scores"][m]["nominal"] for cells in rows.values() for r in cells.values()) for m in modes}
    effects={m:{e:fmean(c[e]["scores"][m]["score"] for c in rows.values()) for e in EFFECTS} for m in modes}
    seeds={s:{m:fmean(r["scores"][m]["score"] for r in cells.values()) for m in modes} for s,cells in rows.items()}
    beats={m:sum(v["affine"]>v[m] for v in seeds.values()) for m in ("original","constant")}
    advance=all(means["affine"]>=means[m]+1 and beats[m]>=2 for m in beats)
    return dict(complete=True,means=means,nominal=unit,effects=effects,seeds=seeds,paired_wins=beats,advance=advance)


def main(root,source,device):
    root.mkdir(exist_ok=True,parents=True)
    protocol=dict(method="Frozen RAW diagnostic. Fit two bounded endpoint gains by least squares on the original sixteen training trajectories at nominal strength. Interpolate linearly in Turbo time and apply the multiplier to the native mask-free generator's scalar output blend before the final bfloat16 cast. Fit a bounded constant multiplier as the control. Recalibrate a single global user dial separately for each mode, then score the original held-out scenes.",
                  limits=list(LIMITS),seeds=list(DEV),effects=list(EFFECTS),arms=["original","constant","affine"],
                  rule="Require at least +1 calibrated point against both original and constant, with at least two of three paired backbone wins against each, to justify an in-engine training test. No diagnostic coefficient is a learned adversarial model or a product candidate.",
                  source={str(p.relative_to(PRODUCT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          (Path(__file__),HERE/"effect_trials.py",HERE/"toy.py",HERE/"located_score.py",PRODUCT/"lumen_studio/particles.py")})
    if (root/"protocol.json").exists() and read(root/"protocol.json")!=protocol:
        raise ValueError("Registered time-gain diagnostic changed")
    save(root/"protocol.json",protocol)
    times=read(source/"pilot.json")["teacher_timesteps"]
    rows={}
    for s in DEV:
        cells={}
        for e in EFFECTS:
            p=root/f"{s}-{e}.json"
            if not p.exists():
                save(p,replay(source,s,e,device,times))
            cells[e]=read(p)
        rows[str(s)]=cells
    save(root/"evidence.json",rows)
    save(root/"decision.json",summary(rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("source",type=Path)
    parser.add_argument("--device",default="cuda:0")
    a=parser.parse_args()
    main(a.root,a.source,a.device)

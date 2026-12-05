"""Run one independently fitted effect/recipe/seed of the three-effect transfer benchmark."""
import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch

from toy import (GAINS, VARIATION, atomic_json, measure, open_training,
                 runtime, scene_scores, scenes, training_cache, trajectory, V2)

EFFECTS = ("constant", "context", "quadrant")
RECIPES = ("baseline", "spatial", "stabilized", "shuffle", "scale", "router", "edit", "time", "time-shuffle", "sequence")

@dataclass
class Scenes:
    x: torch.Tensor
    tokens: torch.Tensor
    group: torch.Tensor
    mask: torch.Tensor
    gate: torch.Tensor
    shift: torch.Tensor

    @classmethod
    def make(cls, seed, count, device, effect):
        x, tokens, positive, group = scenes(seed, count, device)
        if effect == "context":
            # Magnitude depends only on unedited coordinates of a neutral context token.
            gate = .35 + 1.3 * torch.sigmoid(2 * (tokens[:, 1, :4].norm(dim=1) - 1.9))
        else:
            gate = torch.ones(count, device=device)
        mask = torch.ones_like(x[:, :1])
        if effect == "quadrant":
            coords = torch.arange(4, device=device) // 2
            top = (tokens[:, 1, 4] > 0).long()
            left = (tokens[:, 1, 5] > 0).long()
            mask = ((coords[None, :, None] == top[:, None, None]) &
                    (coords[None, None, :] == left[:, None, None]))[:, None, None].to(x.dtype)
        return cls(x,tokens,group,mask,gate,positive-tokens)

    def predictor(self, rt, dose, scale, indices=slice(None)):
        neutral = self.tokens[indices]
        edited = neutral + dose * self.gate[indices,None,None] * self.shift[indices]
        coefficient = self.mask[indices] * scale
        def field(x, t, _):
            base = rt.predict(x, t, neutral)
            full = rt.predict(x, t, edited)
            return (base.float() + coefficient * (full.float() - base.float())).to(base.dtype)
        return field

    def panel(self, rt, scale):
        with rt.mixer.scales({}):
            _, off = trajectory(rt,self.x,self.tokens)
            _, half = trajectory(rt,self.x,self.tokens,predict=self.predictor(rt,.5,scale))
            _, full = trajectory(rt,self.x,self.tokens,predict=self.predictor(rt,1.,scale))
        for expected in (half, full):
            torch.testing.assert_close(scene_scores(off,expected,expected)[0],torch.ones(len(off),device=off.device,dtype=torch.double))
            assert torch.all(scene_scores(off,expected,off)[0] == 0)
        return self.x,self.tokens,self.group,off,half,full


def rms(delta):
    return delta.double().square().mean().sqrt().item()


@torch.no_grad()
def train_scale(rt, data, effect):
    # Match teacher endpoint RMS to the constant edit on training scenes only.
    _, off = trajectory(rt,data.x,data.tokens)
    _, reference = trajectory(rt,data.x,data.tokens+data.shift)
    desired = rms(reference-off)
    scale = 1.
    for _ in range(5):
        _, end = trajectory(rt,data.x,data.tokens,predict=data.predictor(rt,1.,scale))
        actual = rms(end-off)
        if abs(actual/desired-1)<.025:
            return scale,desired,actual
        scale *= desired / actual
    raise ValueError(f"Unmatched training effect energy for {effect}: {actual} vs {desired}")


def run(recipe,effect,seed,dest,device,steps,extended=False):
    start=time.monotonic()
    rt=runtime(seed,device)
    rt.identity=dict(rt.identity,protocol="multi-effect-v1")
    train,cal,test=(Scenes.make(seed+offset,n,rt.device,effect) for offset,n in ((10000,64),(20000,64),(30000,128)))
    scale,reference,actual=train_scale(rt,train,effect)
    # Materialize both held-out target panels before the first optimizer step.
    calibration,test_panel=cal.panel(rt,scale),test.panel(rt,scale)
    set_hash=hashlib.sha256()
    for data in (train,cal,test):
        for v in (data.x,data.tokens,data.mask,data.gate):
            set_hash.update(v.cpu().numpy().tobytes())
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        cache,_,_=training_cache(root/'teachers',rt,seed+10000,teacher_id=effect,
            scene_batch=(train.x,train.tokens,train.tokens+train.shift,train.group),
            teacher_field=train.predictor(rt,1.,scale))
        def admit(request):
            if request["cache_fingerprint"]!=cache.index["fingerprint"] or request["model_identity"]!=rt.identity:
                return False
            with torch.no_grad(),rt.mixer.scales({}):
                for i in (0,19,63):
                    row=cache[i*8+3]
                    x=row["latent"].to(rt.device)
                    ix=slice(i,i+1)
                    reobs=train.predictor(rt,1.,scale,ix)(x,row["timestep"],None)
                    torch.testing.assert_close(reobs.cpu(),row["positive"],rtol=.03,atol=.035)
                    torch.testing.assert_close(rt.predict(x,row["timestep"],train.tokens[ix]).cpu(),
                                               row["neutral"],rtol=.03,atol=.035)
            return True
        owner=open_training(rt,cache,root/'fit',VARIATION,mode='fresh',cohort_id="multieffect-transfer",
               architecture=V2,paired_spectral_norm=True,pair_width=128,pair_coordinates='edit' if recipe=='edit' else 'absolute',
               pair_trial='baseline' if recipe=='edit' else recipe,sigma=.15,seed=seed,preset='unified_v17',batch_size=2,response_scale=1.,
               total_steps=1024,lr=.00075,d_lr_mult=12.,prior_lr_mult=40.,ema_decay=None,native_admission=admit)
        try:
            for tick in range(1,steps+1):
                metrics=owner.update()
                if tick%64==0: print('step',tick,'d_loss',metrics['d_loss'],flush=True)
            predictions={}
            gains = (*GAINS,6.,7.,8.,9.,10.) if extended else GAINS
            curve=[measure(rt,calibration,a,predictions) for a in gains]
            alpha=max(curve,key=lambda d:(d['score'],-d['strength']))['strength']
            cache_preds={}
            scored=measure(rt,test_panel,alpha,cache_preds)
            unit=measure(rt,test_panel,1.,cache_preds)
            result=dict(protocol='quadrant-scale-ablation-v1' if extended else 'multi-effect-v1',seed=seed,effect=effect,recipe=recipe,steps=steps,
                        score=scored['score'],selected=scored,unit=unit,calibration=curve,
                        train_norm=dict(scale=scale,reference=reference,actual=actual),
                        data_sha256=set_hash.hexdigest(),geometry=owner.options['geometry'],seconds=time.monotonic()-start)
            atomic_json(dest,result)
            print('done',recipe,effect,seed,result['score'],flush=True)
        finally:
            owner.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--effect',choices=EFFECTS,required=True)
    p.add_argument('--recipe',choices=RECIPES,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=448)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--extended',action='store_true')
    a=p.parse_args()
    run(a.recipe,a.effect,a.seed,a.output,a.device,a.steps,a.extended)

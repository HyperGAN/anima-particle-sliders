"""Measure native placement and dose from frozen spatial logits on independent scenes."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import torch

from effect_trials import Scenes, response_diagnostics, train_scale
from located_score import pair_score, references
from located_screen import digest
from lumen_studio.particles import ParticleAdapter
from reachability_screen import read, save
from toy import GAINS, runtime, trajectory

TEMPERATURES = (1, 2, 4, 8)
DOSES = (*GAINS, 6., 7., 8., 9., 10.)
POLICIES = (("flat", 1), *product(("learned", "pure"), TEMPERATURES))


def routing_mask(logits, mixture, temperature, policy, multiplier):
    if policy == "flat":
        return torch.ones_like(logits)
    p = (logits.flatten(1) * (temperature * multiplier)).softmax(1).reshape_as(logits)
    if policy == "pure":
        return logits.shape[-2] * logits.shape[-1] * p
    if policy != "learned":
        raise ValueError("Unknown mixture intervention")
    return 1 + mixture[:, None, None] * (logits.shape[-2] * logits.shape[-1] * p - 1)


def key(policy, multiplier):
    return f"{policy}-{multiplier}"


@dataclass
class Evaluator:
    rt: object
    data: Scenes
    panel: tuple
    refs: tuple
    delta: torch.Tensor
    logits: torch.Tensor
    mixture: torch.Tensor
    temperature: torch.Tensor
    donor: torch.Tensor

    def mask(self, policy, t):
        return routing_mask(self.logits, self.mixture, self.temperature, policy, t)[:, None, None]

    def evaluate(self, m, doses, *, detailed=False):
        results = []
        n = len(self.data.x)
        for i in range(0, len(doses), 4):
            group = doses[i:i+4]
            ks = torch.tensor([v*f for v in group for f in (.5, 1.)], device=self.rt.device)
            neutral = self.data.tokens.repeat(len(ks), 1, 1)
            edited = (self.data.tokens[None] + ks[:,None,None,None]*self.delta[None]).reshape_as(neutral)
            masks = m.repeat(len(ks), 1, 1, 1, 1)
            def field(x, time, _):
                off = self.rt.predict(x, time, neutral)
                moved = self.rt.predict(x, time, edited)
                return (off + masks * (moved - off)).to(self.rt.dtype)
            end = trajectory(self.rt, self.data.x.repeat(len(ks),1,1,1,1), neutral, predict=field)[1]
            for d, (half, full) in zip(group, end.reshape(len(group), 2, n, *self.data.x.shape[1:])):
                row = pair_score(self.panel, self.refs, self.data.mask, half, full)
                row["strength"] = d
                if detailed:
                    row["diagnostics"] = response_diagnostics(self.panel[3], self.panel[5], full, self.data.mask)
                    row["mask_mass_inside"] = (m*self.data.mask).flatten(1).sum(1).div(m.flatten(1).sum(1)).mean().item()
                results.append(row)
        return results


@contextmanager
@torch.no_grad()
def frozen_evaluator(fit_file, phase):
    fit = read(fit_file)
    assert fit["recipe"] == "simplex-mix" and fit["steps"] == 448
    raw = fit_file.with_suffix(".weights") / "raw.safetensors"
    assert digest(raw) == fit["archive"][raw.name]
    seed, effect = fit["seed"], fit["effect"]
    rt = runtime(seed,"cuda:0")
    rt.identity = dict(rt.identity,protocol="multi-effect-v1")
    try:
        adapter = ParticleAdapter.for_export(rt.transformer,raw).to(rt.device)
        adapter.load_export(str(raw),model_identity=rt.identity)
        blend = adapter.field_blend
        training = Scenes.make(seed+10000,64,rt.device,effect)
        scale,*_ = train_scale(rt,training,effect)
        offset,n = (20000,64) if phase=="calibration" else (30000,128)
        data = Scenes.make(seed+offset,n,rt.device,effect)
        panel = data.panel(rt,scale)
        refs = references(rt,data,scale,panel)
        x = data.tokens.flatten(1)
        xs = x*blend.weights()
        row,col = blend.mask(torch.cat((xs,torch.zeros_like(xs)),1)).chunk(2,1)
        delta,original = blend(data.tokens,adapter.branches[0],adapter.particles)
        perm = torch.randperm(n,generator=torch.Generator().manual_seed(seed+3991)).to(rt.device)
        donor = torch.empty_like(perm); donor[perm]=perm.roll(1)
        ev = Evaluator(rt,data,panel,refs,delta,row[:,:,None]+col[:,None,:],
                       (x@blend.mixture_weight+blend.mixture_bias).sigmoid(),
                       1+torch.nn.functional.softplus(blend.temperature_logit),donor)
        torch.testing.assert_close(ev.mask("learned",1),original)
        common = dict(fit_sha=digest(fit_file),raw_sha=digest(raw),effect=effect,seed=seed,phase=phase,
                      mixture_quantiles=ev.mixture.quantile(torch.tensor([0.,.25,.5,.75,1.],device=rt.device)).tolist(),
                      temperature=ev.temperature.item())
        yield ev, common, fit
    finally:
        rt.mixer.close()


@torch.no_grad()
def run(fit_file, output, phase, choice_file=None, calibration=None):
    with frozen_evaluator(fit_file, phase) as (ev, common, fit):
        donor, seed, effect = ev.donor, common["seed"], common["effect"]
        if phase=="calibration":
            selections={}
            for law,t in POLICIES:
                m=ev.mask(law,t)
                curve=ev.evaluate(m, DOSES)
                best=max(curve,key=lambda r:(r["score"],-r["strength"]))
                shuffled=ev.evaluate(m[donor],[best["strength"]])[0]
                selections[key(law,t)]=dict(selected=best,drop=best["score"]-shuffled["score"],curve=curve)
            base=selections["learned-1"]["selected"]
            original_cal=max(fit["calibration"],key=lambda r:(r["score"],-r["strength"]))
            if abs(base["score"]-original_cal["score"])>1e-5 or base["strength"]!=original_cal["strength"]:
                raise ValueError("Original calibration was not reproduced")
            save(output,dict(**common,policies=selections))
        else:
            fixed=read(choice_file)
            choices=read(calibration)
            assert choices["fit_sha"]==common["fit_sha"] and fixed["calibrations"][str(seed)]==digest(calibration)
            t=fixed["temperature"]
            selected={}
            for law,mult in dict.fromkeys((("learned",1),("flat",1),("pure",1),("learned",t),("pure",t))):
                k=key(law,mult); d=choices["policies"][k]["selected"]["strength"]
                m=ev.mask(law,mult)
                intact=ev.evaluate(m,[d],detailed=True)[0]
                shuffled=ev.evaluate(m[donor],[d])[0]
                selected[k]=dict(intact=intact,shuffled=shuffled["score"],drop=intact["score"]-shuffled["score"])
            b=selected["learned-1"]
            if abs(b["intact"]["score"]-fit["score"])>1e-5:
                raise ValueError("Original held-out native score differs")
            if effect=="quadrant" and abs(b["drop"]-fit["mask_swap"]["drop"])>1e-5:
                raise ValueError("Frozen mask shuffle differs from original")
            save(output,dict(**common,selected=selected,choice_sha=digest(choice_file)))



if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit",type=Path);p.add_argument("output",type=Path);p.add_argument("phase",choices=("calibration","heldout"))
    p.add_argument("--choice",type=Path);p.add_argument("--calibration",type=Path)
    a=p.parse_args();run(a.fit,a.output,a.phase,a.choice,a.calibration)

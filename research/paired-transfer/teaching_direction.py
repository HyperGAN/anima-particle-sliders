"""Measure the field direction taught by critics facing distinct fixed generators."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

import torch
from particlegan import get_recipe, scale_learning_rates
from particlegan.training import bind_formulation_records
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from dose_shape import native
from effect_trials import Scenes, train_scale
from lumen_studio.comparison import PairedFormCritic
from toy import atomic_json, runtime

SEEDS = (44101, 44203, 44317)
ARMS = ('intercept', 'centered', 'donor', 'untrained')
GENERATORS = ('under', 'over', 'wrong-site')
SIGMA = .15


class SceneIntercept(PairedFormCritic):
    def __init__(self, variant):
        super().__init__(8, 1., spectral_norm=True, reference_head='aligned')
        self.variant = variant
        sn = nn.utils.spectral_norm
        self.bias = nn.Sequential(sn(nn.Linear(16, 32)), nn.GELU(), sn(nn.Linear(32, 1)))
        self.bias_gain = nn.Parameter(torch.zeros(()))

    def forward(self, response, condition):
        ref, neutral = (part.reshape_as(response) for part in condition.chunk(2, dim=1))
        candidate = ref + self.response_scale * response
        if self.variant == 'donor':
            # Reassign the desired edit while keeping neutral and presented candidate fixed.
            ref = neutral + (ref - neutral).roll(1, dims=0)
        base = self.paired_bilinear(candidate, ref, neutral)
        features = torch.cat((ref, neutral), 1).movedim(1, -1).reshape(len(ref), -1, 16)
        bias = self.bias(features).mean((1, 2))
        gain = self.bias_gain if self.variant != 'centered' else 0. * self.bias_gain
        return base + gain * bias


def fit(arm, seed, neutral, reference, generated, *, factory=SceneIntercept):
    torch.manual_seed(seed + 41)
    critic = factory(arm)
    labels = torch.Generator().manual_seed(seed + 73)
    eps = torch.Generator().manual_seed(seed + 97)
    recipe = get_recipe('unified_v17', lr=.00075, d_lr_mult=12., prior_lr_mult=40., batch_size=2,
                        total_steps=1024, num_particles=256, z_dim=4, ema_decay=0.)
    unused_network = nn.Linear(1, 1)
    optimizers = recipe.make_optimizers(unused_network, critic, None)
    _, opt = optimizers
    loss = recipe.make_loss()
    penalty = recipe.make_critic_penalty(opt, collect_stats=True)
    bind_formulation_records(recipe, opt, loss, None, generator=unused_network)
    rates = [[g['lr'] for g in optimizer.param_groups] for optimizer in optimizers]
    cond = torch.cat((reference.flatten(1), neutral.flatten(1)), 1)
    trace = []
    for i in range(64):
        start = (2 * i) % len(reference)
        if start == 0:
            order = torch.randperm(len(reference), generator=labels)
        row = order[start:start+2]
        real = SIGMA * torch.randn(reference[row].shape, generator=eps)
        fake = real + (generated[row] - reference[row])
        if arm == 'untrained':
            with torch.no_grad():
                critic(real, cond[row]); critic(fake, cond[row])
            continue
        scale_learning_rates(i, recipe, optimizers, rates, None)
        opt.zero_grad(set_to_none=True)
        adv = loss.d_loss(critic(real, cond[row]), critic(fake, cond[row]))
        reg = penalty(critic, real, fake, cond[row])
        total = adv + reg
        if not torch.isfinite(total):
            raise ValueError('Nonfinite diagnostic loss')
        total.backward()
        if any(not p.grad.isfinite().all() for p in critic.parameters() if p.grad is not None):
            raise ValueError('Nonfinite critic gradient')
        opt.step()
        trace.append([i+1, adv.item(), reg.item()])
    return critic.eval(), trace


def evaluate(critic, seed, neutral, reference, generated, mask):
    cond = torch.cat((reference.flatten(1), neutral.flatten(1)), 1)
    rng = torch.Generator().manual_seed(seed + 303)
    grad = torch.zeros_like(reference)
    for _ in range(16):
        eps = SIGMA * torch.randn(reference.shape, generator=rng)
        field = generated.detach().requires_grad_()
        scores = critic(eps + (field-reference), cond)
        grad += torch.autograd.grad(scores.sum(), field)[0].detach() / 16
    def proj(a, b):
        return F.cosine_similarity(a.flatten(1).double(), b.flatten(1).double())
    toward = proj(grad, reference-generated)
    along = proj(grad, reference-neutral)
    energy = grad.double().square().sum(1).flatten(1)
    denom = energy.sum(1).clamp_min(1e-30)
    return dict(residual_cosine=toward.mean().item(), positive_scenes=int((toward>0).sum()),
                target_direction_cosine=along.mean().item(),
                in_target_region=((energy*mask.flatten(1)).sum(1)/denom).mean().item(),
                in_displaced_region=((energy*mask.roll(2,-1).flatten(1)).sum(1)/denom).mean().item(),
                gradient_rms=grad.square().mean().sqrt().item())


def run(folder):
    folder.mkdir(exist_ok=True,parents=True)
    code = Path(__file__).resolve().parent
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    source = [Path(__file__),code/'dose_shape.py',code.parents[1]/'lumen_studio/comparison.py']
    protocol = dict(dev=SEEDS, arms=ARMS, fixed_generators=GENERATORS, effect='quadrant', D_steps=64, G_steps=0,
                    sigma=SIGMA, train=64, heldout=128, noise_draws=16, t=650,
                    method='train D independently for each fixed G; score gradient against current remaining field error',
                    gate='Each seed needs residual cosine >.25 separately under and over, and wrong-site in-target fraction >.15 above donor. Credit the intercept only if it exceeds the centered control on average under/over cosine by .05 on every seed.',
                    source={p.name:sha(p) for p in source})
    proto = folder/'protocol.json'
    if proto.exists() and json.loads(proto.read_text())!=json.loads(json.dumps(protocol)):
        raise ValueError('Teaching-direction protocol differs')
    atomic_json(proto,protocol)
    if (folder/'decision.json').exists():return
    rows={}
    for seed in SEEDS:
        rt = runtime(seed,'cpu')
        train = Scenes.make(seed+10000,64,rt.device,'quadrant')
        held = Scenes.make(seed+30000,128,rt.device,'quadrant')
        scale,*_=train_scale(rt,train,'quadrant')
        off,ref,fields=native(rt,train,scale,True)
        eo,er,eval_fields=native(rt,held,scale,True)
        rt.mixer.close()
        result=rows[str(seed)]={}
        for state,key in zip(GENERATORS,('0.5','1.5','wrong-site'),strict=True):
            group=result[state]={}
            for arm in ARMS:
                path=folder/str(seed)/state/arm
                path.mkdir(exist_ok=True,parents=True)
                dest,weights=path/'result.json',path/'critic.safetensors'
                if dest.exists():
                    d=json.loads(dest.read_text())
                    assert d['arm']==arm and d['seed']==seed and d['state']==state and sha(weights)==d['weights_sha256']
                else:
                    critic,trace=fit(arm,seed,off,ref,fields[key]);v=evaluate(critic,seed,eo,er,eval_fields[key],held.mask)
                    save_file({k:t.detach().contiguous() for k,t in critic.state_dict().items()},str(weights))
                    d=dict(arm=arm,seed=seed,state=state,evaluate=v,trace=trace,intercept_gain=critic.bias_gain.item(),weights_sha256=sha(weights))
                    atomic_json(dest,d);print(seed,state,arm,v,flush=True)
                group[arm]=d['evaluate']
    def teaches(d,arm):
        return (all(d[k][arm]['residual_cosine']>.25 for k in ('under','over')) and
                d['wrong-site'][arm]['in_target_region']-d['wrong-site']['donor']['in_target_region']>.15)
    passes={a:all(teaches(d,a) for d in rows.values()) for a in ('intercept','centered')}
    value=passes['intercept'] and all(fmean(d[k]['intercept']['residual_cosine']-d[k]['centered']['residual_cosine'] for k in ('under','over'))>=.05 for d in rows.values())
    atomic_json(folder/'decision.json',dict(diagnostic=rows,teaching=passes,intercept_advantage=value,solved=False,promoted=None))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    run(parser.parse_args().folder.resolve())

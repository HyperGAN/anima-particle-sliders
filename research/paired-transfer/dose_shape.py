"""Train-only discriminator experiment measuring location and dose preferences."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from particlegan import get_recipe,scale_learning_rates
from particlegan.training import bind_formulation_records
from dataclasses import replace

from effect_trials import Scenes,train_scale
from lumen_studio.comparison import PairedFormCritic
from lumen_studio.pair_relation import LearnedPairRelation
from toy import atomic_json,runtime,trajectory

ARMS=('relation','bilinear','shuffled','frozen')
REGIMES=('under','balanced')
SEED=24247
DOMAIN=.15


@torch.no_grad()
def native(rt,scenes,scale,full_eval=False):
    latent,off=trajectory(rt,scenes.x,scenes.tokens)[0][1]
    off=off.squeeze(2)
    def field(data,gain):
        return data.predictor(rt,gain,scale)(latent,650.,None).squeeze(2)
    ref=field(scenes,1.)
    if not full_eval:return off,ref
    fields={str(d):field(scenes,d) for d in (0.,.5,.75,1.,1.25,1.5,2.)}
    assert torch.equal(fields['0.0'],off)
    for name,site in (('wrong-site',scenes.mask.roll(2,-1)),('diffuse',torch.ones_like(scenes.mask))):
        fields[name]=off+matched_norm(field(replace(scenes,mask=site),1.)-off,ref-off)
    return off,ref,fields


def matched_norm(edit,ref):
    scale=ref.double().flatten(1).norm(dim=1)/edit.double().flatten(1).norm(dim=1).clamp_min(1e-15)
    return edit*scale.to(edit).view(-1,1,1,1)


def make_critic(arm):
    if arm=='bilinear':
        return PairedFormCritic(8,1.,spectral_norm=True,reference_head='aligned')
    return LearnedPairRelation(8,1.,shuffled=arm=='shuffled')


def fit(arm,regime,off,ref,steps,*,seed=SEED,factory=make_critic):
    torch.manual_seed(seed+415)
    critic=factory(arm)
    # This is a critic-only capability diagnostic. The unused network supplies
    # the public optimizer factory's G argument; only D ever takes a step.
    unused_network=nn.Linear(1,1)
    recipe=get_recipe('unified_v17',lr=.00075,d_lr_mult=12.,prior_lr_mult=40.,batch_size=2,
                      total_steps=1024,num_particles=256,z_dim=4,ema_decay=0.)
    og,od=recipe.make_optimizers(unused_network,critic,None)
    loss=recipe.make_loss()
    penalty=recipe.make_critic_penalty(od,collect_stats=True)
    bind_formulation_records(recipe,od,loss,None,generator=unused_network)
    if arm=='frozen':
        critic.encoder.eval().requires_grad_(False)
    rates=[[g['lr'] for g in opt.param_groups] for opt in (og,od)]
    labels=torch.Generator().manual_seed(seed+12)
    tensor_rng=torch.Generator().manual_seed(seed+45)
    trace=[]
    for i in range(steps):
        if (i*2)%len(ref)==0:
            order=torch.randperm(len(ref),generator=labels)
        j=(i*2)%len(ref);ix=order[j:j+2]
        b,t=off[ix],ref[ix];delta=t-b
        # The cases and noise are drawn for both regimes to preserve row and noise parity.
        u=torch.rand(2,generator=tensor_rng).view(-1,1,1,1)
        noise=DOMAIN*torch.randn(t.shape,generator=tensor_rng)
        perm=torch.stack([torch.randperm(delta.shape[-1]*delta.shape[-2],generator=tensor_rng) for _ in range(2)])
        shuffled=delta.flatten(2).gather(2,perm[:,None].expand(-1,delta.shape[1],-1)).reshape_as(delta)
        spread=delta.mean((-2,-1),keepdim=True).expand_as(delta)
        mode=torch.rand(2,generator=tensor_rng).view(-1,1,1,1)
        fake=.75*u*delta
        if regime=='balanced':
            fake=torch.where(mode<.25,fake,torch.where(mode<.50,(1.25+.75*u)*delta,
                   torch.where(mode<.75,shuffled,matched_norm(spread,delta))))
        condition=torch.cat((t.flatten(1),b.flatten(1)),1)
        moved=noise+b+fake-t
        scale_learning_rates(i,recipe,(og,od),rates,None)
        od.zero_grad(set_to_none=True)
        adv=loss.d_loss(critic(noise,condition),critic(moved,condition))
        reg=penalty(critic,noise,moved,condition)
        total=adv+reg
        if not torch.isfinite(total):raise ValueError('Nonfinite discriminator update')
        total.backward()
        if not all(torch.isfinite(p.grad).all() for p in critic.parameters() if p.grad is not None):
            raise ValueError('Nonfinite discriminator gradient')
        od.step()
        trace.append([i+1,adv.item(),reg.item()])
    return critic.eval(),trace


def evaluate(critic,off,ref,fields,mask,*,seed=SEED):
    target=ref-off
    cond=torch.cat((ref.flatten(1),off.flatten(1)),1)
    rng=torch.Generator().manual_seed(seed+1523)
    iso=off+.1*matched_norm(torch.randn(off.shape,generator=rng),target)
    values={k:torch.zeros(len(ref),dtype=torch.double) for k in fields}
    grads={k:torch.zeros_like(ref) for k in ('mid','isotropic')}
    for _ in range(16):
        noise=DOMAIN*torch.randn(ref.shape,generator=rng)
        with torch.no_grad():
            for k,v in fields.items():
                values[k]+=critic(noise+(v-ref),cond).double()/16
        for k,v in (('mid',off+.5*target),('isotropic',iso)):
            leaf=v.detach().requires_grad_()
            grad=torch.autograd.grad(critic(noise+(leaf-ref),cond).sum(),leaf)[0]
            grads[k]+=grad.detach()/16
    win={k:(values['1.0']>v).double().mean().item() for k,v in values.items() if k!='1.0'}
    margins={k:(values['1.0']-v).mean().item() for k,v in values.items()}
    def cos(x,y):
        return F.cosine_similarity(x.flatten(1).double(),y.flatten(1).double(),dim=1).mean().item()
    # A spatially uniform gradient has nonzero uncentered mask cosine, so
    # also report centered alignment and fraction of all energy in target.
    spatial=mask.flatten(1)
    grad={}
    for k,g in grads.items():
        power=g.square().sum(1).flatten(1)
        grad[k]=dict(field_cosine=cos(g,target),spatial_energy_cosine=cos(power,spatial),
                     centered_spatial_cosine=cos(power-power.mean(1,keepdim=True),spatial-spatial.mean(1,keepdim=True)),
                     in_region_fraction=((power*spatial).sum(1)/power.sum(1).clamp_min(1e-20)).mean().item())
    return dict(wins=win,margins=margins,gradient=grad)


def passes(arms):
    names=('0.5','1.5','wrong-site','diffuse')
    a=arms['relation']
    minwin=lambda d:min(d['wins'][k] for k in names)
    ga=a['gradient']['mid']['spatial_energy_cosine']
    if minwin(a)<.80 or ga<.35:return False
    for k in ('bilinear','shuffled','frozen'):
        other=arms[k]
        if minwin(a)-minwin(other)<.15 and ga-other['gradient']['mid']['spatial_energy_cosine']<.10:
            return False
    return not (max(abs(a['wins'][k]-arms['frozen']['wins'][k]) for k in names)<=.05 and
                abs(ga-arms['frozen']['gradient']['mid']['spatial_energy_cosine'])<=.05)


def main(folder):
    folder.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path(__file__).parents[2]/'lumen_studio/pair_relation.py']
    spec=dict(seed=SEED,effects=['quadrant'],method='discriminator-only capability diagnostic, no generator training or promotion',
              steps=64,arms=ARMS,regimes=REGIMES,sigma=DOMAIN,training=64,evaluation=128,timestep=650.,eps_draws=16,
              rule='Per exposure regime: minimum correct-over-{.5,1.5,wrong-site,diffuse} win >=.80; mid spatial cosine >=.35; minimum win >=.15 or cosine >=.10 over each control; frozen within .05 on all comparable outcomes disqualifies',
              source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    proto=folder/'protocol.json'
    if proto.is_file() and json.loads(proto.read_text())!=json.loads(json.dumps(spec)):raise ValueError('Sealed critic diagnostic differs')
    atomic_json(proto,spec)
    if (folder/'decision.json').is_file():return
    rt=runtime(SEED,'cpu')
    train=Scenes.make(SEED+10000,64,rt.device,'quadrant')
    held=Scenes.make(SEED+30000,128,rt.device,'quadrant')
    scale,*_=train_scale(rt,train,'quadrant')
    off,ref=native(rt,train,scale)
    eo,er,fields=native(rt,held,scale,True)
    rt.mixer.close()
    final={}
    for regime in REGIMES:
        final[regime]={}
        for arm in ARMS:
            base=folder/regime/arm
            base.mkdir(parents=True,exist_ok=True)
            dest=base/'result.json'
            if dest.exists():
                old=json.loads(dest.read_text())
                if hashlib.sha256((base/'critic.safetensors').read_bytes()).hexdigest()!=old['weights_sha256']:
                    raise ValueError('Stored critic differs')
                final[regime][arm]=old['eval'];continue
            critic,trace=fit(arm,regime,off,ref,64)
            outcome=evaluate(critic,eo,er,fields,held.mask)
            state=base/'critic.safetensors'
            save_file({k:v.detach().cpu().contiguous() for k,v in critic.state_dict().items()},str(state))
            atomic_json(dest,dict(arm=arm,regime=regime,train_loss=trace,eval=outcome,weights_sha256=hashlib.sha256(state.read_bytes()).hexdigest()))
            final[regime][arm]=outcome
            print(regime,arm,outcome['wins'],flush=True)
    eligibility={r:passes(final[r]) for r in REGIMES}
    atomic_json(folder/'decision.json',dict(diagnostic=final,eligible_regimes=eligibility,solved=False,
                next_stock='original recipe' if eligibility['under'] else 'generator exposure test' if eligibility['balanced'] else None))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder.resolve())

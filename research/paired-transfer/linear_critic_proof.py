"""Exercise native generator and critic coupling on fresh throwaway stock owners."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from effect_trials import Scenes, train_scale
from lumen_studio.comparison import PairedFormCritic
from lumen_studio.edit_coordinate_critic import EditCoordinateCritic, LINEAR_TRIALS
from reachability_screen import save
from toy import runtime, training_cache, open_training, VARIATION, V2


def same(a,b):
    return a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)


def state(module):
    return {k:v.detach().cpu().clone() for k,v in module.state_dict().items()}


def reference_gradient(critic, sample):
    _,noise,condition,target,_=sample
    ref,neutral=(x.reshape_as(target) for x in condition.chunk(2,1))
    ref=ref.detach().requires_grad_()
    # Hold the reconstructed candidate constant while moving the clean reference.
    candidate=neutral+noise
    d=(candidate-ref)/critic.response_scale
    score=critic(d,torch.cat((ref.flatten(1),neutral.flatten(1)),dim=1))
    grad,=torch.autograd.grad(score.sum(),ref)
    return grad.detach().flatten(2)


def graph(owner,sample):
    ids,noise,cond,target,selected=sample
    generated=owner.game._generated(ids,selected)
    fake=noise+(generated-target)/owner.game.response_scale
    score=owner.game.critic(fake,cond).sum()
    grads=torch.autograd.grad(score,(owner.adapter.field_blend.mask.weight,owner.adapter.field_blend.displacement,
                                   owner.adapter.particles),allow_unused=True)
    if any(g is None or not torch.isfinite(g).all() for g in grads):
        raise ValueError("Native score graph disconnected or nonfinite")
    return {k:g.norm().item() for k,g in zip(("mask","displacement","bank"),grads)}


def verify(seed, folder):
    rt=runtime(seed,"cpu")
    rt.identity=dict(rt.identity,protocol="multi-effect-v1")
    with TemporaryDirectory() as work:
        tmp=Path(work)
        scene=Scenes.make(seed+10000,64,rt.device,"quadrant")
        scale,*_=train_scale(rt,scene,"quadrant")
        cache,*_=training_cache(tmp/"cache",rt,seed+10000,teacher_id="quadrant",
            scene_batch=(scene.x,scene.tokens,scene.tokens+scene.shift,scene.group),teacher_field=scene.predictor(rt,1.,scale))
        cache.max_shards=len(cache.index["shards"])
        initial_g={};initial_d={};ref_grads={};observations={}
        for arm in ("factor-linear",*LINEAR_TRIALS):
            owner=open_training(rt,cache,tmp/arm,VARIATION,mode="fresh",cohort_id="multieffect-transfer",
                architecture=V2,paired_spectral_norm=True,pair_width=128,pair_trial=arm,sigma=.03,seed=seed,
                preset="unified_v17",batch_size=8,response_scale=1.,total_steps=1024,lr=.003,
                d_lr_mult=3.,prior_lr_mult=10.,ema_decay=None)
            try:
                critic=owner.game.critic
                if owner.adapter.field_blend.mode!="factor-linear":
                    raise ValueError("Wrong generator for critic study")
                initial_g[arm]=state(owner.adapter)
                sample=owner.game._batch("g")
                if arm in LINEAR_TRIALS:
                    if not isinstance(critic,EditCoordinateCritic) or critic.mode!=LINEAR_TRIALS[arm]:
                        raise ValueError("Wrong quadratic critic")
                    assert owner.game.response_scale==critic.response_scale==1 and owner.game.sigma==.03
                    assert 0<critic.training_edit_rms and torch.isclose(critic.feature_scale,
                        torch.hypot(critic.training_edit_rms,torch.tensor(.03)))
                    torch.testing.assert_close(critic.gains,torch.tensor([.01,.01]),rtol=0,atol=0)
                    initial_d[arm]=state(critic)
                    order=critic.site_order.detach().clone()
                    critic.eval()
                    ref_grads[arm]=reference_gradient(critic,sample)
                elif not isinstance(critic,PairedFormCritic):
                    raise ValueError("Wrong incumbent critic")
                critic.eval()
                before=graph(owner,sample)
                if min(before["mask"],before["displacement"])<=0:
                    raise ValueError("No native gradient to the spatial and edit parameters")
                if torch.count_nonzero(owner.adapter.branches[0].up.weight) or before["bank"]!=0:
                    raise ValueError("Unexpected bank derivative through the stock zero-initialized up projection")
                critic.train()
                owner.update()
                critic.eval()
                after=graph(owner,sample)
                if min(after.values())<=0:
                    raise ValueError("Native critic failed to reach mask, displacement and bank after the first stock update")
                observations[arm]=dict(initial=before,after_one=after)
            finally:
                owner.close()
        if not all(same(initial_g["factor-linear"],v) for v in initial_g.values()):
            raise ValueError("Generators differed before training")
        aligned,permuted=LINEAR_TRIALS
        if not same(initial_d[aligned],initial_d[permuted]):raise ValueError("Quadratic initializations differ")
        a,b=ref_grads[aligned],ref_grads[permuted]
        if torch.allclose(a,b):raise ValueError("Reference gradient ignores the spatial control")
        torch.testing.assert_close(b[:,:,order],a,rtol=1e-3,atol=1e-6)
        result=dict(seed=seed,device="cpu",native_bfloat16=True,generator_tensors=len(initial_g[aligned]),
            quadratic_tensors=len(initial_d[aligned]),reference_gradient_rms=(b-a).square().mean().sqrt().item(),
            permuted_back_max_error=(b[:,:,order]-a).abs().max().item(),gradients=observations)
        folder.mkdir(parents=True,exist_ok=True)
        save(folder/f"proof-{seed}.json",result)
        print("Verified native graph",seed,observations,flush=True)

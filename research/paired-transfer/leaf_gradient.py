"""Compare fixed-critic generator score ascent to squared-error descent at the spatial mask."""
import torch
from torch.nn import functional as F


def measure_mask_gradient(rt, owner, data, scale, seed):
    critic = owner.game.critic
    training = critic.training
    critic.eval()
    try:
        with torch.no_grad(), rt.mixer.scales({}):
            ix = slice(0,16)
            x,caption = data.x[ix],data.tokens[ix]
            base = rt.predict(x,650.,caption)
            target = data.predictor(rt,1.,scale,ix)(x,650.,None)
            adapter = owner.adapter
            edit,mask = adapter.field_blend(caption,adapter.branches[0],adapter.particles)
            delta = rt.predict(x,650.,caption+edit)-base
        mask = mask.detach().requires_grad_()
        prediction = (base+mask*delta).to(rt.dtype).float()
        target = target.float()
        target4 = target.squeeze(2)
        cond = torch.cat((target4.flatten(1),base.flatten(1)),1)
        noise = torch.randn(target4.shape,generator=torch.Generator().manual_seed(seed+541)).to(target)
        response = noise*owner.game.sigma+(prediction.squeeze(2)-target4)/owner.game.response_scale
        score_gradient = torch.autograd.grad(critic(response,cond).sum(),mask,retain_graph=True)[0]
        field_gradient = torch.autograd.grad(-(prediction-target).square().mean(),mask)[0]
        cosine = F.cosine_similarity(score_gradient.flatten(1).double(),field_gradient.flatten(1).double(),dim=1)
        return dict(scenes=len(caption), timestep=650., statistic="fixed-critic score ascent vs training-field MSE descent at the mask",
                    mean_cosine=cosine.mean().item(), edited_field_rms=delta.square().mean().sqrt().item(),
                    critic_gradient_rms=score_gradient.square().mean().sqrt().item(),
                    field_gradient_rms=field_gradient.square().mean().sqrt().item())
    finally:
        critic.train(training)

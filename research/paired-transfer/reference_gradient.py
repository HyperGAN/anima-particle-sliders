"""Held-out fixed-candidate critic derivative under a counterfactual reference edit."""
import torch


def probe(rt, owner, data, scale, seed):
    critic=owner.game.critic
    training=critic.training
    critic.eval()
    try:
        with torch.no_grad(),rt.mixer.scales({}):
            neutral=rt.predict(data.x,650.,data.tokens).squeeze(2).detach().float()
            target=data.predictor(rt,1.,scale)(data.x,650.,None).squeeze(2).detach().float()
        shifted=neutral+(target-neutral).roll(2,dims=-1)
        generator=torch.Generator().manual_seed(seed+847)
        eps=torch.randn(target.shape,generator=generator).to(target)*owner.game.sigma
        def gradient(reference):
            generated=neutral.detach().requires_grad_(True)
            condition=torch.cat((reference.flatten(1),neutral.flatten(1)),1).detach()
            response=eps+(generated-reference)/owner.game.response_scale
            score=critic(response,condition)
            return torch.autograd.grad(score.sum(),generated)[0].detach()
        a,b=gradient(target),gradient(shifted)
        def cosine(x,y):
            return torch.nn.functional.cosine_similarity(x.double().flatten(1),y.double().flatten(1),dim=1)
        rotation=1-cosine(a,b)
        relative=(b-a).square().mean().sqrt()/a.square().mean().sqrt().clamp_min(1e-12)
        progress=cosine(b-a,shifted-target)
        return dict(count=len(target),timestep=650.,dial=0.,candidate='fixed neutral; shared noise',
                    rotation=rotation.mean().item(),progress_cosine=progress.mean().item(),
                    relative_gradient_change=relative.item())
    finally:
        critic.train(training)

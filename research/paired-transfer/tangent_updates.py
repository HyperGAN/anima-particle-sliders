"""Observe the trained coefficient update on a fixed training panel at native t=650."""
import torch
from lumen_studio.tangent_basis import DOSE
from toy import VARIATION


class TangentUpdates:
    ticks = (1,16,64,224,448)

    @torch.no_grad()
    def __init__(self,owner,rt,cache):
        self.owner,self.rt=owner,rt
        self.blend=owner.adapter.field_blend
        rows=[cache[8*scene+1] for scene in range(16)]
        def collect(k):
            return torch.cat([r[k] for r in rows]).to(rt.device)
        self.c,self.x,self.target=(collect(k) for k in ("embedding","latent","positive"))
        self.t=float(rows[0]["timestep"])
        assert all(float(r["timestep"])==self.t for r in rows)
        with rt.mixer.scales({}):
            zero=rt.predict(self.x,self.t,self.c)
            self.basis=torch.stack([rt.predict(self.x,self.t,self.c+DOSE*u)-zero for u in self.blend.directions],1).detach()
        self.rows=[]
        self.hook=owner.game.opt_g.register_step_pre_hook(self.grad_norms)

    def grad_norms(self,opt,args,kwargs):
        if self.owner.game.completed_steps+1 in self.ticks:
            self.head_norm=torch.stack([p.grad.detach().norm() for p in self.blend.coefficient_head.parameters()]).norm().item()
            self.displacement_norm=self.blend.displacement.grad.detach().norm().item()

    @torch.no_grad()
    def before(self,tick):
        if tick not in self.ticks:return
        self.old=self.blend.coefficients(self.c).detach()
        with self.rt.mixer.scales({VARIATION:1.}):
            self.error=(self.target-self.rt.predict(self.x,self.t,self.c)).detach()

    @torch.no_grad()
    def after(self,tick):
        if tick not in self.ticks:return
        change=((self.blend.coefficients(self.c)-self.old)*self.basis).sum(1).double().flatten()
        truth=self.error.double().flatten()
        norm=change.norm()*truth.norm()
        self.rows.append(dict(tick=tick,coefficient_gradient_norm=self.head_norm,
            displacement_gradient_norm=self.displacement_norm,induced_field_update_norm=change.norm().item(),
            field_update_error_cosine=(change@truth/norm).item() if norm>0 else None))
        self.old=self.error=None

    def close(self):
        self.hook.remove()


@torch.no_grad()
def spatial_swap(rt,owner,test,panel,references,selected,seed):
    """Swap only the centered spatial coefficient maps between unseen scenes."""
    from located_score import measure
    from lumen_studio.tangent_basis import COUNT
    blend=owner.adapter.field_blend
    permutation=torch.randperm(len(test.x),generator=torch.Generator().manual_seed(seed+213)).to(rt.device)
    donor=torch.empty_like(permutation)
    donor[permutation]=permutation.roll(1)
    def swap(module,inputs,output):
        values=output.reshape(len(donor),COUNT,16)
        centered=values-values.mean(-1,keepdim=True)
        return (values.mean(-1,keepdim=True)+centered[donor]).reshape_as(output)
    def score():
        return measure(rt,panel,references,test.mask,selected["strength"],{})["score"]
    intact=score()
    if abs(intact-selected["score"])>1e-5:
        raise ValueError("Native coefficient-map replay differs from the intact held-out score")
    hook=blend.coefficient_head.register_forward_hook(swap)
    try:
        permuted=score()
    finally:
        hook.remove()
    return dict(intact=intact,permuted=permuted,drop=intact-permuted)

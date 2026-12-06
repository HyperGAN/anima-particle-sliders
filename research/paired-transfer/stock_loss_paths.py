"""Read the two gradient paths of a single stock generator loss without changing its value."""
import torch


def vector(tensors):
    return torch.cat([t.detach().reshape(-1).double() for t in tensors])


def parts(total, via, toward):
    direct=total-via
    def cosine(a,b):
        length=a.norm()*b.norm()
        return float(a@b/length) if length>1e-25 else None
    norm=total.norm().item()
    return dict(total_norm=norm,logit_norm=via.norm().item(),direct_norm=direct.norm().item(),
                logit_over_total=via.norm().item()/norm if norm>1e-25 else None,
                direct_over_total=direct.norm().item()/norm if norm>1e-25 else None,
                direct_norm_share=direct.norm().item()/(via.norm()+direct.norm()).item() if (via.norm()+direct.norm()).item()>1e-25 else None,
                total_toward_projection=float((-total)@toward/toward.norm()) if toward.norm()>1e-25 else None,
                logit_toward_projection=float((-via)@toward/toward.norm()) if toward.norm()>1e-25 else None,
                direct_toward_projection=float((-direct)@toward/toward.norm()) if toward.norm()>1e-25 else None,
                logit_direct_cosine=cosine(via,direct),logit_total_cosine=cosine(via,total),
                total_teaching_cosine=cosine(-total,toward),logit_teaching_cosine=cosine(-via,toward),
                direct_teaching_cosine=cosine(-direct,toward))


class LossPathObserver:
    def __init__(self,game,adapter,ticks):
        self.game=game;self.ticks=set(ticks);self.rows=[];self.samples=[];self.pending=None
        blend = adapter.field_blend
        self.groups = {"mask": list(blend.mask.parameters()), "displacement": [blend.displacement]}
        trained = {id(p) for group in game.opt_g.param_groups for p in group["params"]}
        if any(id(p) not in trained for group in self.groups.values() for p in group):
            raise ValueError("Mask and displacement must be owned by the stock generator optimizer")
        self.original = game.loss.g_loss
        self.hook = game.critic.register_forward_pre_hook(self.capture)
        game.loss.g_loss = self.observe

    def capture(self,module,args):
        if self.game.completed_steps+1 in self.ticks and not any(p.requires_grad for p in module.parameters()):
            self.samples.append(args[0])

    def observe(self,fake_logits,real_logits,*args,**kwargs):
        loss=self.original(fake_logits,real_logits,*args,**kwargs)
        tick=self.game.completed_steps+1
        if tick not in self.ticks:return loss
        if len(self.samples)!=2:raise ValueError(f'Expected the two native G forwards, received {len(self.samples)}')
        fake,real=self.samples;self.samples=[]
        if not fake.requires_grad or real.requires_grad:raise ValueError('Unexpected native sample graph')
        grads=lambda y,x,**kw:torch.autograd.grad(y,x,retain_graph=True,allow_unused=True,**kw)
        total,=grads(loss,fake);coef,=grads(loss,fake_logits)
        if total is None:raise ValueError('Disconnected total generator field')
        if coef is None:via=torch.zeros_like(fake)
        else:
            via,=grads(fake_logits,fake,grad_outputs=coef.detach())
            if via is None:via=torch.zeros_like(fake)
        toward=(real-fake).detach()
        row=dict(tick=tick,field=parts(vector([total]),vector([via]),vector([toward])),
                 loss=float(loss.detach()),fake_logit_coefficient=coef.detach().flatten().tolist() if coef is not None else None)
        all_params=[p for group in self.groups.values() for p in group]
        def pull(c):
            values=grads(fake,all_params,grad_outputs=c.detach())
            return {id(p):(g.detach() if g is not None else torch.zeros_like(p)) for p,g in zip(all_params,values,strict=True)}
        a,b,c=map(pull,(total,via,toward));move={}
        for k,group in self.groups.items():
            full,from_logits,wanted=(vector([v[id(p)] for p in group]) for v in (a,b,c))
            row[k]=parts(full,from_logits,wanted)
            move[k]=(vector(group),-full,wanted)
        self.pending=row,move
        return loss

    def finish_step(self,tick):
        if tick not in self.ticks:return
        row,move=self.pending
        if row['tick']!=tick:raise ValueError('Mismatched real optimizer step')
        for k,(before,descent,wanted) in move.items():
            actual=vector(self.groups[k])-before
            def cos(v):
                length=actual.norm()*v.norm()
                return (actual@v/length).item() if length>1e-25 else None
            row[k].update(update_norm=actual.norm().item(),update_descent_cosine=cos(descent),update_error_direction_cosine=cos(wanted))
        self.rows.append(row);self.pending=None

    def close(self):
        self.hook.remove()
        self.game.loss.g_loss=self.original

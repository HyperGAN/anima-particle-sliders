"""Measure whether the trained scene's own mask helps at the independently selected dial."""
import torch
from located_score import pair_score
from toy import trajectory


@torch.no_grad()
def mask_swap(rt, data, panel, refs, owner, selected, seed):
    model=owner.adapter
    edit,mask=model.field_blend(data.tokens.float(),model.branches[0],model.particles)
    perm=torch.randperm(len(mask),generator=torch.Generator().manual_seed(seed+3991)).to(mask.device)
    destinations=torch.empty_like(perm)
    destinations[perm]=perm.roll(1)
    def score(m):
        def at(dose):
            caption=data.tokens.float()+dose*edit
            def field(x,t,_):
                off=rt.predict(x,t,data.tokens)
                moved=rt.predict(x,t,caption)
                return (off+m*(moved-off)).to(rt.dtype)
            return trajectory(rt,data.x,data.tokens,predict=field)[1]
        dial=selected['strength']
        return pair_score(panel,refs,data.mask,at(dial/2),at(dial))['score']
    with rt.mixer.scales({}):
        intact=score(mask)
        permuted=score(mask[destinations])
    if abs(intact-selected['score'])>1e-6:
        raise ValueError('Mask-only replay differs from the native unpermuted score')
    result=dict(intact=intact,permuted=permuted,drop=intact-permuted,scenes=len(mask))
    if model.field_blend.donor:
        actual=model.field_blend.conditioner(data.tokens)
        result['same_as_original_caption']=int((actual==data.tokens).flatten(1).all(1).sum())
        result['unique_donor_captions']=int(torch.unique(actual.flatten(1),dim=0).shape[0])
    return result

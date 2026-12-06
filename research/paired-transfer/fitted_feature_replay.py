"""Replay a trained spatial mask with its site or gain square inputs ablated after fitting."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import torch

from effect_trials import Scenes,train_scale
from located_score import measure,references
from located_screen import digest
from reachability_screen import read,save
from lumen_studio.particles import ParticleAdapter
from shared_displacement_probe import mask_swap
from toy import runtime,VARIATION


@torch.no_grad()
def replay(path,out,device):
    info=read(path)
    weight=path.with_suffix(".weights")/"raw.safetensors"
    assert digest(weight)==info["archive"][weight.name]
    seed=info["seed"];rt=runtime(seed,device)
    rt.identity=dict(rt.identity,protocol="multi-effect-v1")
    try:
        adapter=ParticleAdapter.for_export(rt.transformer,weight).to(rt.device)
        adapter.load_export(str(weight),model_identity=rt.identity)
        rt.mixer.add(VARIATION,adapter)
        train=Scenes.make(seed+10000,64,rt.device,"quadrant")
        held=Scenes.make(seed+30000,128,rt.device,"quadrant")
        scale,*_=train_scale(rt,train,"quadrant")
        with rt.mixer.scales({}):
            panel=held.panel(rt,scale);refs=references(rt,held,scale,panel)
        blend=adapter.field_blend
        def signed_only(module,args):
            x,=args
            return (torch.cat([x[:,:64],torch.zeros_like(x[:,64:])],1),)
        owner=SimpleNamespace(adapter=adapter)
        rows={}
        for key,layers in (("intact",()),("mask",(blend.mask,)),("gain",(blend.gate,)),("both",(blend.mask,blend.gate))):
            with ExitStack() as stack:
                for layer in layers:stack.callback(layer.register_forward_pre_hook(signed_only).remove)
                item=measure(rt,panel,refs,held.mask,info["selected"]["strength"],{})
                swap=mask_swap(rt,held,panel,refs,owner,item,seed)
                _,mask=blend(held.tokens,adapter.branches[0],adapter.particles)
                spatial=mask[:,0,0].reshape(128,2,2,2,2).mean((2,4)).reshape(128,4)
                true=held.mask[:,0,0].reshape(128,2,2,2,2).mean((2,4)).reshape(128,4).argmax(1)
                rows[key]=dict(score=item["score"],permuted=swap["permuted"],correct_quadrants=int((spatial.argmax(1)==true).sum()),n=128)
        if abs(rows["intact"]["score"]-info["score"])>=1e-5:
            raise ValueError(f"Native {device} intact replay {rows['intact']['score']} differs from archive {info['score']}")
        save(out,dict(recipe=info["recipe"],seed=seed,effect="quadrant",dial=info["selected"]["strength"],
                      raw=digest(weight),receipt=digest(path),rows=rows))
    finally:rt.mixer.close()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("fit",type=Path);p.add_argument("output",type=Path);p.add_argument("--device",default="cuda:0")
    a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True);replay(a.fit,a.output,a.device)

"""Do the saved critics distinguish the correct native field transition from matched shams?"""
from dataclasses import replace
from pathlib import Path
import argparse
import hashlib,json
import torch
from safetensors.torch import load_file
from effect_trials import Scenes,train_scale
from toy import runtime,trajectory,VARIATION,atomic_json
from lumen_studio.particles import ParticleAdapter
from lumen_studio.comparison import PairedFormCritic


def describe(values):
    v=values.double()
    return dict(mean=v.mean().item(),median=v.median().item(),fraction_positive=(v>0).double().mean().item(),zero=int((v==0).sum()))

@torch.no_grad()
def case(src):
    fit=json.loads(src.read_text());seed=fit['seed']
    files=src.with_suffix('.weights')
    for name in ('raw.safetensors','critic.safetensors'):
        assert hashlib.sha256((files/name).read_bytes()).hexdigest()==fit['archive'][name]
    rt=runtime(seed,'cpu');rt.identity=dict(rt.identity,protocol='multi-effect-v1')
    adapter=ParticleAdapter.for_export(rt.transformer,files/'raw.safetensors')
    adapter.load_export(files/'raw.safetensors',model_identity=rt.identity)
    rt.mixer.add(VARIATION,adapter)
    mode={'dual-spatial':None,'dual-bilinear':'aligned','dual-bilinear-null':'shuffled'}[fit['recipe']]
    critic=PairedFormCritic(8,1.,spectral_norm=True,width=128,reference_head=mode).eval()
    critic.load_state_dict(load_file(str(files/'critic.safetensors')))
    train=Scenes.make(seed+10000,64,rt.device,'quadrant');held=Scenes.make(seed+30000,128,rt.device,'quadrant')
    scale,*_=train_scale(rt,train,'quadrant')
    with rt.mixer.scales({}):
        neutral_path,_=trajectory(rt,held.x,held.tokens)
        x,base=neutral_path[1]
        fields={str(d):held.predictor(rt,d,scale)(x,650.,None).squeeze(2) for d in (0.,.25,.5,.75,1.,1.25,1.5,2.)}
        other=replace(held,mask=held.mask.roll(2,dims=-1)).predictor(rt,1.,scale)(x,650.,None).squeeze(2)
    neutral=base.squeeze(2)
    assert torch.equal(fields['0.0'],neutral)
    target=fields['1.0']
    norm=lambda v:v.double().flatten(1).norm(dim=1)
    goal=norm(target-neutral)
    def match_energy(v):
        delta=v-neutral
        return neutral+(goal/norm(delta)).view(-1,1,1,1).to(delta)*delta
    fields['wrong-site']=match_energy(other)
    fields['diffuse']=match_energy(replace(held,mask=torch.ones_like(held.mask)).predictor(rt,1.,scale)(x,650.,None).squeeze(2))
    for name in ('wrong-site','diffuse'):
        torch.testing.assert_close(norm(fields[name]-neutral),goal,rtol=1e-5,atol=1e-7)
    with rt.mixer.scales({VARIATION:1.}):
        fields['trained-unit']=rt.predict(x,650.,held.tokens).squeeze(2)
    with rt.mixer.scales({VARIATION:fit['selected']['strength']}):
        fields['trained-selected']=rt.predict(x,650.,held.tokens).squeeze(2)
    cond=torch.cat([target.flatten(1),neutral.flatten(1)],1)
    rng=torch.Generator().manual_seed(seed+291)
    scores={k:torch.zeros(len(held.x),dtype=torch.double) for k in fields}
    for _ in range(16):
        noise=.15*torch.randn(target.shape,generator=rng)
        for k,v in fields.items():
            logits=critic(noise+(v-target),cond)
            scores[k]+=logits.double()/16
    pairs=[('1.0',k) for k in ('0.0','0.5','0.75','1.25','1.5','2.0','wrong-site','diffuse','trained-unit','trained-selected')]
    result={f'{p} over {q}':describe(scores[p]-scores[q]) for p,q in pairs}
    mu={k:v.mean().item() for k,v in scores.items()}
    rt.mixer.close()
    return dict(recipe=fit['recipe'],seed=seed,effect='quadrant',trained_fixture_score=fit['score'],raw_sha256=fit['archive'],
                centered_mean_logits={k:v-mu['1.0'] for k,v in mu.items()},paired_logit_gaps=result)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('quadrant_folder',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    out=dict(scope='Frozen critic preferences on 128 unseen neutral-trajectory native latents at t=650. Each scene averages 16 common-noise samples at training sigma .15. Wrong-site and diffuse edits are matched to the correct full-dose field RMS per scene. A large logit is preferred by the critic; these comparisons are readouts only.',rows=[case(p) for p in sorted(args.quadrant_folder.glob('*/*.json'))])
    assert len(out['rows'])==3
    atomic_json(args.output,out)
    for row in out['rows']:
        print(row['recipe'],{p:round(v['fraction_positive'],3) for p,v in row['paired_logit_gaps'].items()},flush=True)

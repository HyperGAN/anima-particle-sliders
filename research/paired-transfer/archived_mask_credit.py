"""Can the score gradient of an actually trained game teach a spatial mask on unseen captions?"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import load_file

from effect_trials import Scenes, train_scale
from field_information import fit, predict
from lumen_studio.comparison import PairedFormCritic
from lumen_studio.particles import ParticleAdapter
from toy import VARIATION, atomic_json, runtime, training_cache

SEEDS=(22003,33427,33547)
MODES=('trained','donor','random','field-mse')


def quadrant_sum(values):
    # The diagnostic has four named region choices. The fit never reads which
    # choice the teacher requested on any training scene.
    return values.reshape(-1,2,2,2,2).sum((2,4)).reshape(-1,4)


def mask_labels(values):
    centered=values-values.mean(1,keepdim=True)
    normalized=centered/values.std(1,unbiased=False,keepdim=True).clamp_min(1e-10)
    return normalized.argmax(1).cpu().numpy(), normalized.cpu().numpy()


def measure(rt, adapter, trained, initial, xs, ts, text, neutral, ref, noise, donor, mode):
    with torch.no_grad(),rt.mixer.scales({}):
        displacement, learned_mask=adapter.field_blend(text,adapter.branches[0],adapter.particles)
        delta=rt.predict(xs,ts,text+displacement)-neutral
    if mode=='field-mse':
        mask=torch.full_like(learned_mask,.5,requires_grad=True)
        pred=(neutral+mask*delta).to(rt.dtype).float()
        grad=torch.autograd.grad(-.5*(pred-ref).square().sum(),mask)[0]
        return quadrant_sum(grad.detach())
    target=neutral+donor if mode=='donor' else ref
    critic=initial if mode=='random' else trained
    cond=torch.cat((target.flatten(1),neutral.flatten(1)),1)
    total=torch.zeros_like(learned_mask)
    for eps in noise:
        mask=torch.full_like(learned_mask,.5,requires_grad=True)
        pred=(neutral+mask*delta).to(rt.dtype).float()
        out=critic(eps+(pred-target).squeeze(2),cond)
        grad=torch.autograd.grad(out.sum(),mask)[0]
        total+=grad.detach()/len(noise)
    return quadrant_sum(total)


def run_one(path,output):
    row=json.loads(path.read_text());seed=row['seed'];files=path.with_suffix('.weights')
    assert row['effect']=='quadrant' and row['recipe']=='shared-bilinear' and row['steps']==448
    for k,v in row['archive'].items():assert hashlib.sha256((files/k).read_bytes()).hexdigest()==v
    rt=runtime(seed,'cpu');rt.identity=dict(rt.identity,protocol='multi-effect-v1')
    adapter=ParticleAdapter.for_export(rt.transformer,files/'raw.safetensors');adapter.load_export(files/'raw.safetensors',model_identity=rt.identity)
    rt.mixer.add(VARIATION,adapter)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+839)
        def make():return PairedFormCritic(8,1.,spectral_norm=True,reference_head='aligned')
        initial=make();trained=make();trained.load_state_dict(load_file(str(files/'critic.safetensors')))
    trained.eval().requires_grad_(False)
    train=Scenes.make(seed+10000,64,rt.device,'quadrant');held=Scenes.make(seed+30000,128,rt.device,'quadrant')
    scale,*_=train_scale(rt,train,'quadrant')
    with TemporaryDirectory() as tmp:
        cache,_,_=training_cache(Path(tmp)/'cache',rt,seed+10000,teacher_id='quadrant',scene_batch=(train.x,train.tokens,train.tokens+train.shift,train.group),teacher_field=train.predictor(rt,1.,scale))
        rows=[cache[i] for i in range(len(cache))]
    assert len(rows)==512
    per=8;tot={mode:torch.zeros(64,4) for mode in MODES}
    perm=torch.randperm(64,generator=torch.Generator().manual_seed(seed+493));donor_idx=torch.empty_like(perm);donor_idx[perm]=perm.roll(1)
    rng=torch.Generator().manual_seed(seed+781)
    for j in range(per):
        rr=rows[j::per];xs,text,neutral,ref=(torch.cat([r[k] for r in rr]) for k in ('latent','embedding','neutral','positive'))
        ts=torch.tensor([r['timestep'] for r in rr]);assert torch.equal(text,train.tokens)
        off=rt.predict(xs,ts,text);torch.testing.assert_close(off,neutral,atol=0,rtol=0)
        if j==0:
            with torch.no_grad(),rt.mixer.scales({}):
                delta,mask=adapter.field_blend(text,adapter.branches[0],adapter.particles)
                expected=(neutral+mask*(rt.predict(xs,ts,text+delta)-neutral)).to(rt.dtype).float()
            with torch.no_grad(),rt.mixer.scales({VARIATION:1.}): actual=rt.predict(xs,ts,text)
            torch.testing.assert_close(expected,actual,atol=0,rtol=0)
            with torch.no_grad():
                cond=torch.cat((ref[:2].flatten(1),neutral[:2].flatten(1)),1)
                for _ in range(16):initial(torch.zeros_like(ref[:2].squeeze(2)),cond)
            initial.eval().requires_grad_(False)
        eps=.15*torch.randn((16,len(ref),8,4,4),generator=rng)
        for mode in MODES:
            tot[mode]+=measure(rt,adapter,trained,initial,xs,ts,text,neutral,ref,eps,(ref-neutral)[donor_idx],mode)/per
    # Trees see neutral training captions and their assigned VJP labels only.
    # Fit every control before reading held-out target masks for scoring.
    tx=train.tokens.flatten(1).double().numpy();hx=held.tokens.flatten(1).double().numpy()
    outputs={}
    for mode in MODES:
        labels,z=mask_labels(tot[mode]);onehot=np.eye(4)[labels]
        tree=fit(tx,onehot,2)
        pred=predict(tree,hx).argmax(1);fitted=predict(tree,tx).argmax(1)
        outputs[mode]=dict(pred=pred.tolist(),train_labels=labels.tolist(),train_self_accuracy=float((fitted==labels).mean()),
                           standardized_utilities=z.tolist(),mean_within_scene_sd=tot[mode].std(1,unbiased=False).mean().item())
    truth=quadrant_sum(held.mask).argmax(1).numpy();train_truth=quadrant_sum(train.mask).argmax(1).numpy()
    for d in outputs.values():
        d['test_correct']=int((np.asarray(d['pred'])==truth).sum());d['test_quadrant_accuracy']=d['test_correct']/len(truth)
        d['train_utility_agrees_with_teacher']=float((np.asarray(d['train_labels'])==train_truth).mean())
    rt.mixer.close();atomic_json(output,dict(seed=seed,recipe=row['recipe'],fixture_score=row['score'],archive=row['archive'],results=outputs))
    print(seed,{k:d['test_correct'] for k,d in outputs.items()},flush=True)


def main(folder,source):
    folder.mkdir(exist_ok=True,parents=True)
    code=Path(__file__).resolve().parent
    def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
    files=[Path(__file__),code/'field_information.py',code/'toy.py',code/'effect_trials.py',code.parents[1]/'lumen_studio/comparison.py']
    spec=dict(seeds=SEEDS,arms=MODES,sigma=.15,noise_draws=16,location_hypotheses=4,uniform_mask=.5,training_scenes=64,native_rows_per_scene=8,evaluation_scenes=128,
              selection='On >=2/3 backbones: trained tree exact quadrant accuracy >=.60, >=.20 above donor and random, and field-MSE tree >=.90. Diagnostic trees are never used to initialize stock G.',source={p.name:sha(p) for p in files})
    proto=folder/'protocol.json'
    if proto.exists() and json.loads(proto.read_text())!=json.loads(json.dumps(spec)):raise ValueError('Mask credit protocol differs')
    atomic_json(proto,spec)
    outcomes={}
    for s in SEEDS:
        row=source/f'{s}.json'; out=folder/f'seed-{s}.json'
        if not out.exists():run_one(row,out)
        d=json.loads(out.read_text());assert d['archive']==json.loads(row.read_text())['archive'];outcomes[str(s)]=d['results']
    def passes(d):
        a=d['trained']['test_quadrant_accuracy'];return a>=.60 and d['field-mse']['test_quadrant_accuracy']>=.90 and all(a-d[k]['test_quadrant_accuracy']>=.20 for k in ('donor','random'))
    flags={s:passes(d) for s,d in outcomes.items()}
    atomic_json(folder/'decision.json',dict(diagnostic={s:{k:d['test_quadrant_accuracy'] for k,d in v.items()} for s,v in outcomes.items()},criteria_by_seed=flags,eligible=sum(flags.values())>=2,solved=False,promoted=None))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('archived_fits',type=Path)
    a=p.parse_args();main(a.folder.resolve(),a.archived_fits.resolve())

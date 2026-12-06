"""Require exact observed-versus-unobserved native fit parity before attributing gradients."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from effect_trials import run
from toy import atomic_json

ARMS=('edit-quadratic','permuted-quadratic','shared-bilinear')
PILOT=16
SEED=22003
TICKS=(1,2,4,8,16,32,64,128,256,448)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())


def fit(path,arm,steps,ticks,device):
    if not path.is_file():
        path.parent.mkdir(parents=True,exist_ok=True)
        run(arm,'quadrant',SEED,path,device,steps,True,True,observe_ticks=ticks)
    row=read(path);assert row['recipe']==arm and row['steps']==steps and row['seed']==SEED
    assert [r['tick'] for r in row.get('loss_paths',())]==[t for t in ticks if t<=steps]
    assert all(sha(path.with_suffix('.weights')/k)==v for k,v in row['archive'].items())
    return row


def main(folder):
    folder.mkdir(parents=True,exist_ok=True)
    code=Path(__file__).parent
    sources=[Path(__file__),code/'stock_loss_paths.py',code/'effect_trials.py',code.parents[1]/'lumen_studio_scoped/training.py']
    spec=dict(seed=SEED,arms=ARMS,method='Stock adversarial G loss on its own live graph. Compare exact field and generator parameter gradients via fake logits with total and residual; measure the subsequent parameter update. The public particle prior and optimizer have additional behavior.',
              pilot_steps=PILOT,pilot_device='cpu',ticks=TICKS,parity='Check RAW generator, critic and ranked score versus an otherwise identical unobserved fit on each arm.',source={p.name:sha(p) for p in sources})
    dest=folder/'protocol.json'
    if dest.exists() and read(dest)!=json.loads(json.dumps(spec)):raise ValueError('Loss-path protocol differs')
    atomic_json(dest,spec)
    if (folder/'pilot.json').exists():return
    data={}
    for arm in ARMS:
        loc=folder/'pilot'/arm
        observed=fit(loc/'observed.json',arm,PILOT,TICKS,'cpu')
        plain=fit(loc/'control.json',arm,PILOT,(),'cpu');checks={}
        for fname in ('raw.safetensors','critic.safetensors'):
            a=load_file(str(loc/'observed.weights'/fname));b=load_file(str(loc/'control.weights'/fname))
            assert set(a)==set(b)
            checks[fname]=dict(tensors=len(a),different=[k for k,v in a.items() if not torch.equal(v,b[k])])
        exact=observed['score']==plain['score'] and all(not v['different'] for v in checks.values())
        data[arm]=dict(score=observed['score'],control_score=plain['score'],checks=checks,exact=exact,rows=observed['loss_paths'])
        if not exact:
            atomic_json(folder/'observer-error.json',data);raise ValueError('Observer unexpectedly changed training')
    atomic_json(folder/'pilot.json',data);print('parity verified',list(data),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);main(p.parse_args().folder.resolve())

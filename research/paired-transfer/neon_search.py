"""Predeclared three-effect screening and independent confirmation on two GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
from statistics import fmean
import subprocess
import sys

HERE=Path(__file__).resolve().parent
PRODUCT=HERE.parents[1]
EFFECTS=('constant','context','quadrant')
ARMS=('baseline','spatial','stabilized','shuffle')
SCREEN=(4103,4201)
CONFIRM=(5101,5227,5351,5477,5591)

def save(path,data):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(path)

def main(root):
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/'search.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    files=(HERE/'effect_trials.py',HERE/'toy.py',Path(__file__),PRODUCT/'lumen_studio/comparison.py',
           PRODUCT/'lumen_studio/particles.py',PRODUCT/'lumen_studio_scoped/training.py')
    spec=dict(arms=ARMS,effects=EFFECTS,screen=SCREEN,confirmation=CONFIRM,steps=448,gpu_slots=[4,4],
              score='equal mean of calibrated three effect scores across seeds',
              screen_rule='mean gain >=3, positive on both seeds and >=2/3 effects, all six selected gains in [0.5,2]',
              confirmation_rule='mean gain >=2.5 and at least four of five seed means improve',
              negative_control='report shuffled-neutral minus baseline, per effect; never promote control',
              source={str(p.relative_to(PRODUCT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    path=root/'protocol.json'
    if path.is_file() and json.loads(path.read_text())!=json.loads(json.dumps(spec)):raise ValueError('Protocol changed')
    save(path,spec)
    def run(arms,seeds):
        matrix=[(effect,seed,arm) for effect in EFFECTS for seed in seeds for arm in arms]
        def slot(i):
            gpu=i%2
            for effect,seed,arm in matrix[i::8]:
                directory=root/effect/arm
                directory.mkdir(parents=True,exist_ok=True)
                dest=directory/f'{seed}.json'
                if not dest.exists():
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(PRODUCT)+':/tmp/pgan-libs162-fixed',
                             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                    with dest.with_suffix('.log').open('a') as out:
                        subprocess.run([sys.executable,str(HERE/'effect_trials.py'),'--effect',effect,'--seed',str(seed),
                                        '--recipe',arm,'--output',str(dest)],cwd=PRODUCT,env=env,stdout=out,stderr=out,check=True)
                data=json.loads(dest.read_text())
                assert (data['recipe'],data['effect'],data['seed'],data['steps'])==(arm,effect,seed,448)
        with ThreadPoolExecutor(8) as pool:list(pool.map(slot,range(8)))
        def read(e,a,s):return json.loads((root/e/a/f'{s}.json').read_text())
        out={}
        for arm in arms:
            scores=[]; seed_gain={}; effect_gain={}; alphas=[]
            for e in EFFECTS:
                delta=[]
                for seed in seeds:
                    a,b=read(e,arm,seed),read(e,'baseline',seed)
                    assert a['data_sha256']==b['data_sha256'] and a['train_norm']==b['train_norm']
                    scores.append(a['score']);delta.append(a['score']-b['score'])
                    alphas.append(a['selected']['strength'])
                    seed_gain.setdefault(seed,[]).append(delta[-1])
                effect_gain[e]=fmean(delta)
            out[arm]=dict(score=fmean(scores),seed_gains={s:fmean(v) for s,v in seed_gain.items()},
                          effect_gains=effect_gain,gain=fmean(effect_gain.values()),selected_gains=alphas)
        return out
    screen=run(ARMS,SCREEN)
    save(root/'screen.json',screen)
    eligible=[a for a in ('spatial','stabilized') if screen[a]['gain']>=3.
              and all(v>0 for v in screen[a]['seed_gains'].values())
              and sum(v>0 for v in screen[a]['effect_gains'].values())>=2
              and all(.5<=a<=2. for a in screen[a]['selected_gains'])]
    decision=dict(screen=screen,eligible=eligible,promoted=None)
    if eligible:
        best=max(eligible,key=lambda arm:screen[arm]['gain'])
        confirmation=run(('baseline',best),CONFIRM)
        decision['confirmation']=confirmation
        d=confirmation[best]
        if d['gain']>=2.5 and sum(v>0 for v in d['seed_gains'].values())>=4:
            decision['promoted']=best
    save(root/'decision.json',decision)
    print(json.dumps(decision),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output.resolve())

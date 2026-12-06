"""Independent confirmation on the one local-effect comparison still spanning the margin."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
from statistics import fmean, stdev
import sys

from effect_trials import LOCAL_FIELDS, NORM_ARMS
from guard_local_study import guard, native_headroom
from local_spectral_transfer import HERE, PRODUCT, path_for, write
from reachability_screen import launch_fit, read
from toy import COSMOS


SEEDS = (731137, 732211, 733273, 734329, 735389, 736447)
EFFECT = LOCAL_FIELDS[1]
PARENT = '813c207fcba848b950b9a4ce43f842d7802a5020e275272ccb5b599f659e4718'
SOURCE = '3f4888bdfd8f5d08d58236c7ae0cd548ccb013e7'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def register(root, old):
    if digest(old/'decision.json') != PARENT:
        raise ValueError('Wrong preceding study')
    decision = read(old/'decision.json')
    uncertain = [k for k, v in decision['cells'].items() if v['adequate'] and v['above_floor']
                 and v['paired_t95'][0] < -1 <= v['paired_t95'][1]]
    if uncertain != [COSMOS+'/'+EFFECT]:
        raise ValueError('The original study did not single out this cell')
    prior = read(old/'protocol.json')
    if set(SEEDS).intersection(prior['seeds']):
        raise ValueError('The confirmation seeds overlap the discovery seeds')
    for name, expected in prior['source'].items():
        if digest(PRODUCT/name) != expected:
            raise ValueError('The frozen fit implementation changed: '+name)
    frozen = dict(parent_decision_sha256=PARENT, parent_source=SOURCE,
                  source_sha256=digest(Path(__file__)), family=COSMOS, effect=EFFECT,
                  seeds=list(SEEDS), arms=list(NORM_ARMS), parent_registration=prior,
                  selection='The only above-floor cell in the 24-fit discovery experiment whose paired 95% interval crossed −1. All discovery models are excluded from confirmatory statistics.',
                  training='Original fixed 448-update stock game and scene/teacher/dial protocol. Twelve new native fits. Initial generator and first effective critic matrices, teacher fields, model, scenes and all optimizer seeds must agree within each pair.',
                  estimand='Independent mean no-SN minus SN nominal located-effect-transition-v2 score on Cosmos/lower-magnitude. Half and full strengths weighted 1:2. Same one-point margin as the first study.',
                  criterion='Confirmation requires zero divergences, at least one arm averaging >1 nominal point, at least four of six paired differences >=−1, and a one-sided 95% t lower bound strictly above −1 (df=5). If a one-sided 95% upper bound is below −1, call this materially worse. Otherwise unresolved. Also report two-sided 95% interval, every delta, nominal/calibrated scores and spill. Do not pool prior seeds in the confirmatory decision.')
    path = root/'protocol.json'
    if path.exists() and read(path) != frozen:
        raise ValueError('The confirmation has a different registration')
    if not path.exists():write(path, frozen)
    return frozen


def run(root, old):
    q = Queue()
    for n, seed in enumerate(SEEDS):
        # Alternate arm ordering so the first card slot does not select the same critic each seed.
        for arm in NORM_ARMS[::1 if n % 2 == 0 else -1]:
            q.put((seed, arm))
    def worker(gpu):
        while True:
            try: seed, arm = q.get_nowait()
            except Empty: return
            path = path_for(root, COSMOS, EFFECT, arm, seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() or path.with_suffix('.diverged.json').exists():continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), ANIMA_TOY_MAX_ACTIVE_FITS=str((3,7)[gpu]))
            cmd = [sys.executable,'-u',str(HERE/'effect_trials.py'),'--effect',EFFECT,'--recipe',arm,
                   '--seed',str(seed),'--fit-seed','1','--steps','448','--backbone',COSMOS,
                   '--training-scenes','16','--trajectory-schedule','studio10','--extended','--located','--output',str(path)]
            with path.with_suffix('.log').open('a') as log:
                launch_fit(cmd,gpu,env,log,can_start=lambda g,f: guard(old/'gpu-reservation.json',g,f) and native_headroom(g,f))
    with (root/'study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(10) as pool:
            xs = [pool.submit(worker,g) for g in (0,1,1,0,1,1,0,1,1,1)]
            for x in xs:x.result()
        write(root/'decision.json', summarize(root))


def summarize(root):
    rows = []
    for seed in SEEDS:
        arms = {}
        for arm in NORM_ARMS:
            path = path_for(root, COSMOS, EFFECT, arm, seed)
            if path.with_suffix('.diverged.json').exists():
                arms[arm] = dict(failure=read(path.with_suffix('.diverged.json')))
                continue
            r = read(path)
            assert (r['backbone'],r['effect'],r['recipe'],r['seed'],r['fit_seed'],r['steps'])==(COSMOS,EFFECT,arm,seed,1,448)
            assert (r['protocol'],r['training_method'],r['actual_sigma'],r['schedule_horizon'])==('located-effect-transition-v2','stock-unified_v17',.15,1024)
            a = r['paired_ablation']; assert (a['target_sites'],a['total_sites'],a['protected_endpoint_max_error'])==(8,16,0)
            assert a['trained_spectral_hooks']==(3 if arm==NORM_ARMS[0] else 0)
            folder = path.with_suffix('.weights')
            assert r == read(folder/'result.json') and all(digest(folder/n)==h for n,h in r['archive'].items())
            s = read(folder/'raw.scoped.json'); opts=s['options']
            assert (s['selection'],s['ema_decay'],s['completed_steps'])==('raw',None,448)
            assert (opts['seed'],opts['batch_size'],opts['sigma'],opts['response_scale'],opts['total_steps'],opts['preset'])==(1,2,.15,1.,1024,'unified_v17')
            assert opts['learning_rates']==dict(lr=.00075,d_lr_mult=12.,prior_lr_mult=40.)
            arms[arm]=dict(unit=r['unit'],selected=r['selected'],half=a['nominal_half'],full=r['diagnostics']['unit'],
                           initial=a['initial'],model=a['backbone'],scenes=r['data_sha256'],teacher=a['training_teacher'],
                           curve=r['curved_teacher'],selection=r['training_selection'],archive=r['archive'],fit_sha256=digest(path))
        pair = dict(seed=seed, arms=arms)
        if all('failure' not in v for v in arms.values()):
            sn, ordinary = arms.values()
            for k in ('initial','model','scenes','teacher','curve','selection'):assert sn[k]==ordinary[k],k
            pair['delta'] = ordinary['unit']['score']-sn['unit']['score']
        rows.append(pair)
    if any('delta' not in p for p in rows):
        return dict(pairs=rows,conclusion='Diverged',confirmed=False)
    ds=[p['delta'] for p in rows];mean=fmean(ds);se=stdev(ds)/math.sqrt(len(ds))
    means={a:fmean(p['arms'][a]['unit']['score'] for p in rows) for a in NORM_ARMS}
    floor=max(means.values())>1; n_ok=sum(d>=-1 for d in ds)
    lower,upper=mean-2.015048373333*se,mean+2.015048373333*se
    confirmed=floor and n_ok>=4 and lower>-1
    conclusion=('Below sensitivity floor' if not floor else 'Confirmed' if confirmed else
                'Materially worse' if upper< -1 else 'Unresolved')
    return dict(pairs=rows,nominal_means=means,delta=mean,above_floor=floor,within_margin=n_ok,
                directional_95_limits=[lower,upper],two_sided_t95=[mean-2.570581835636*se,mean+2.570581835636*se],
                confirmed=confirmed,conclusion=conclusion)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('discovery',type=Path)
    p.add_argument('--register',action='store_true');a=p.parse_args();register(a.root,a.discovery)
    if not a.register:run(a.root,a.discovery)

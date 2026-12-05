"""Two new 512-update supervised probes with training fields only, followed by frozen component swaps."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from located_screen import digest
from reachability_screen import HERE, PRODUCT, launch_fit, read, save

ARMS=('pos-sep-oracle','pos-sep-mean-oracle')
SEED=22003


def main(folder,baseline,baseline_swaps,audit):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    base=read(baseline)
    assert (base['effect'],base['steps'],base['recipe'],base['seed'])==('quadrant',512,'dual-oracle',SEED)
    swap=read(baseline_swaps)
    assert swap['weights_sha256']==base['archive']['raw.safetensors']
    checked=read(audit)
    # All score arithmetic, original toy trajectory and sham definitions are identical.
    for n in ('located_score.py','located_shams.py','toy.py'):
        assert digest(HERE/n)==checked['source'][n]
    assert all(max(r['sham_means'].values())<90 for r in checked['rows'])
    files=[HERE/n for n in ('effect_trials.py','mask_reachability.py','field_component_probe.py','located_score.py','located_archive.py')]
    files.extend(PRODUCT/n for n in ('lumen_studio/comparison.py','lumen_studio/particles.py','lumen_studio_scoped/training.py'))
    spec=dict(primary=checked['protocol'],arms=ARMS,dev=[SEED],effects=['quadrant'],steps=512,training='supervised diagnostic only',
              external_dense_control=digest(baseline),sham_audit_sha256=digest(audit),
              rule='hold >=60; >=20 better than fixed-mean null; teacher-edit+learned-mask >=80; in-region energy >=.8; absolute train-hold gap <12; later GAN also needs passing critic diagnostic',
              source={str(p.relative_to(PRODUCT)):digest(p) for p in files})
    protocol=folder/'protocol.json'
    if protocol.exists() and read(protocol)!=json.loads(json.dumps(spec)): raise ValueError('Sealed mask probe changed')
    save(protocol,spec)
    def work(item):
        gpu,arm=item
        path=folder/'quadrant'/arm/f'{SEED}.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=f'{PRODUCT}:/tmp/pgan-libs162-fixed',
                 OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        if not path.exists():
            with path.with_suffix('.log').open('a') as log:
                launch_fit([sys.executable,str(HERE/'effect_trials.py'),'--recipe',arm,'--effect','quadrant','--seed',str(SEED),
                            '--steps','512','--extended','--located','--output',str(path)],gpu,env,log)
        run=read(path)
        assert run['data_sha256']==base['data_sha256'] and run['train_norm']==base['train_norm']
        assert run['training_method']=='supervised-diagnostic' and run['steps']==512
        detail=folder/(arm+'-components.json')
        if not detail.exists():
            with detail.with_suffix('.log').open('a') as log:
                subprocess.run([sys.executable,str(HERE/'field_component_probe.py'),str(path),str(detail)],cwd=PRODUCT,env=env,stdout=log,stderr=log,check=True)
        return run,read(detail)
    with ThreadPoolExecutor(2) as pool:
        results=dict(zip(ARMS,pool.map(work,enumerate(ARMS))))
    summaries={}
    for arm,(run,details) in dict(results,mlp=(base,swap)).items():
        results_by_split=details['results']
        summaries[arm]=dict(score=run['score'],inside=run['diagnostics']['selected']['output_energy_in_region'],
                            train=results_by_split['training']['learned-edit+learned-mask'][0]['score'],
                            held=results_by_split['heldout']['learned-edit+learned-mask'][0]['score'],
                            exact_edit=results_by_split['heldout']['teacher-edit+learned-mask'][0]['score'],
                            exact_mask=results_by_split['heldout']['learned-edit+teacher-mask'][0]['score'])
    a,b=(summaries[k] for k in ARMS)
    eligible=(a['score']>=60 and a['score']-b['score']>=20 and a['exact_edit']>=80 and a['inside']>=.8 and abs(a['train']-a['held'])<12)
    decision=dict(diagnostic=summaries,mask_eligible_for_adversarial=eligible,promoted=None,solved=False)
    save(folder/'decision.json',decision)
    print(json.dumps(decision),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','baseline','baseline_swaps','audit'):p.add_argument(name,type=Path)
    a=p.parse_args()
    main(a.folder.resolve(),a.baseline.resolve(),a.baseline_swaps.resolve(),a.audit.resolve())

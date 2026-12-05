"""Test whether a learned local reference interaction improves the stock-GAN toy fit."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import fmean

from located_screen import digest
from reachability_screen import EFFECTS, HERE, PRODUCT, read, run_fits, save

CONTROL, ALIGNED, SHUFFLED = 'dual-spatial','dual-bilinear','dual-bilinear-null'
ARMS = {name:(name,448) for name in (CONTROL,ALIGNED,SHUFFLED)}
DEV = (24247,)
FRESH = (25147,25253,25409,25523,25633)


def phase(folder, seeds):
    run_fits(folder,list(ARMS),seeds,ARMS,located=True)
    def run(name,e,s):
        return read(folder/e/name/f'{s}.json')
    for e in EFFECTS:
        for s in seeds:
            rows=[run(a,e,s) for a in ARMS]
            assert len({r['data_sha256'] for r in rows})==1 and all(r['train_norm']==rows[0]['train_norm'] for r in rows)
    out={}
    for name in ARMS:
        scores={e:fmean(run(name,e,s)['score'] for s in seeds) for e in EFFECTS}
        grads=[run(name,'quadrant',s)['reference_gradient'] for s in seeds]
        out[name]=dict(score=fmean(scores.values()),effects=scores,rotation=fmean(g['rotation'] for g in grads),
                       progress_cosine=fmean(g['progress_cosine'] for g in grads),
                       by_seed={s:fmean(run(name,e,s)['score'] for e in EFFECTS) for s in seeds})
    return out


def main(folder,audit):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    shams=read(audit)
    assert len(shams['rows'])==3 and all(max(r['sham_means'].values())<90 for r in shams['rows'])
    for name,sha in shams['source'].items():
        if digest(HERE/name)!=sha:raise ValueError('Audit source changed')
    assert not set(shams['seeds']) & (set(DEV)|set(FRESH))
    src=[HERE/f for f in ('effect_trials.py','located_score.py','located_archive.py','reference_gradient.py','reference_screen.py',
                          'toy.py','reachability_screen.py','caption_order_probe.py')]
    src.extend(PRODUCT/n for n in ('lumen_studio/comparison.py','lumen_studio/particles.py','lumen_studio_scoped/training.py'))
    spec=dict(primary=shams['protocol'],sham_audit_sha256=digest(audit),arms=ARMS,dev=DEV,fresh=FRESH,effects=EFFECTS,
              screen='aligned mean >=92, quadrant >=88 and >10 points above shuffled; held-out score-gradient rotation >.05 and progress cosine >.1',
              confirmation='mean >=95 and at least four of five seed wins vs both controls, with positive quadrant gain over shuffled',
              source={str(p.relative_to(PRODUCT)):digest(p) for p in src})
    p=folder/'protocol.json'
    if p.exists() and read(p)!=json.loads(json.dumps(spec)):raise ValueError('Sealed critic study changed')
    save(p,spec)
    if (folder/'decision.json').exists():return
    dev=phase(folder,DEV)
    r=dev[ALIGNED]
    eligible=(r['score']>=92 and r['effects']['quadrant']>=88 and r['effects']['quadrant']-dev[SHUFFLED]['effects']['quadrant']>10
              and r['rotation']>.05 and r['progress_cosine']>.1)
    result=dict(screen=dev,eligible=eligible,promoted=None,solved=False)
    save(folder/'screen.json',result)
    if eligible:
        fresh=phase(folder/'confirmation',FRESH)
        wins={a:sum(fresh[ALIGNED]['by_seed'][s]>fresh[a]['by_seed'][s] for s in FRESH) for a in (CONTROL,SHUFFLED)}
        solved=(fresh[ALIGNED]['score']>=95 and min(wins.values())>=4 and fresh[ALIGNED]['effects']['quadrant']>fresh[SHUFFLED]['effects']['quadrant'])
        result.update(confirmation=fresh,wins=wins,solved=solved,promoted=ALIGNED if solved else None)
    save(folder/'decision.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('audit',type=Path)
    a=p.parse_args()
    main(a.folder.resolve(),a.audit.resolve())

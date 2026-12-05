"""Matched shared-edit, unrelated-caption and free-edit fits at original caption precision."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import fmean

from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS, HERE, PRODUCT, read, run_fits, save

ALIGNED,DONOR,FREE='shared-disp-g','shared-disp-donor','dual-precast'
ARMS={k:(k,448) for k in (ALIGNED,DONOR,FREE)}
DEV=(30211,)
FRESH=(31039,31151,31267,31379,31513)


def phase(folder,seeds):
    run_fits(folder,list(ARMS),seeds,ARMS,located=True)
    rows={a:{(s,e):read(folder/e/a/f'{s}.json') for e in EFFECTS for s in seeds} for a in ARMS}
    for k in rows[ALIGNED]:
        assert all(rows[a][k]['data_sha256']==rows[ALIGNED][k]['data_sha256']
                   and rows[a][k]['train_norm']==rows[ALIGNED][k]['train_norm'] for a in ARMS)
    result={}
    for a,data in rows.items():
        means={e:fmean(data[s,e]['score'] for s in seeds) for e in EFFECTS}
        r=dict(effects=means,score=fmean(means.values()),by_seed={s:fmean(data[s,e]['score'] for e in EFFECTS) for s in seeds},
               quadrant_cosine=fmean(data[s,'quadrant']['diagnostics']['selected']['mean_cosine'] for s in seeds))
        if a!=FREE:
            r['mask_permutation_drop']=fmean(data[s,'quadrant']['mask_swap']['drop'] for s in seeds)
        result[a]=r
    return result


def main(folder,shams,precision):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    witness=read(precision)
    if witness['protocol']!=PROTOCOL or len(witness['rows'])!=3:raise ValueError('Missing native precision validation')
    for d in witness['rows']:
        assert abs(d['means'][ALIGNED]-100)<1e-7 and abs(d['means'][FREE]-100)<1e-7
    audit=read(shams)
    for n in ('toy.py','located_shams.py','located_score.py'):
        assert digest(HERE/n)==audit['source'][n]
    assert all(max(r['sham_means'].values())<90 for r in audit['rows'])
    assert not (set(audit['seeds'])|{r['seed'] for r in witness['rows']}) & (set(DEV)|set(FRESH))
    files=[HERE/n for n in ('shared_displacement_screen.py','shared_displacement_probe.py','precision_reach.py','effect_trials.py',
                            'located_archive.py','located_score.py','toy.py','reachability_screen.py','caption_order_probe.py')]
    files.extend(PRODUCT/n for n in ('lumen_studio/shared_displacement.py','lumen_studio/backends/anima.py',
                 'lumen_studio/particles.py','lumen_studio/comparison.py','lumen_studio_scoped/training.py'))
    spec=dict(primary=PROTOCOL,shams=digest(shams),native_precision=digest(precision),arms=ARMS,dev=DEV,fresh=FRESH,effects=EFFECTS,
              critic='stock existing W128 paired; sigma=.15 response_scale=1',
              screen='mean >=90, quadrant >=85, quadrant >15 AND context >10 above unrelated-caption control, mask-only permutation drop >15, quadrant cosine >=.7',
              confirmation='mean >=95 on five fresh seeds, at least four seed wins vs each control, mean positive quadrant mask-permutation drop',
              source={str(p.relative_to(PRODUCT)):digest(p) for p in files})
    p=folder/'protocol.json'
    if p.exists() and read(p)!=json.loads(json.dumps(spec)):raise ValueError('Sealed shared-displacement protocol changed')
    save(p,spec)
    if (folder/'decision.json').is_file():return
    dev=phase(folder,DEV)
    a,b=dev[ALIGNED],dev[DONOR];q=a['effects']['quadrant']
    eligible=(a['score']>=90 and q>=85 and q-b['effects']['quadrant']>15 and a['effects']['context']-b['effects']['context']>10
              and a['mask_permutation_drop']>15 and a['quadrant_cosine']>=.7)
    decision=dict(screen=dev,eligible=eligible,solved=False,promoted=None)
    save(folder/'screen.json',decision)
    if eligible:
        fresh=phase(folder/'confirmation',FRESH)
        wins={arm:sum(fresh[ALIGNED]['by_seed'][s]>fresh[arm]['by_seed'][s] for s in FRESH) for arm in (FREE,DONOR)}
        solved=fresh[ALIGNED]['score']>=95 and min(wins.values())>=4 and fresh[ALIGNED]['mask_permutation_drop']>0
        decision.update(confirmation=fresh,wins=wins,promoted=ALIGNED if solved else None,solved=solved)
    save(folder/'decision.json',decision)
    print(json.dumps(decision),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('folder','shams','precision'):p.add_argument(key,type=Path)
    a=p.parse_args()
    main(a.folder.resolve(),a.shams.resolve(),a.precision.resolve())

"""Isolate the common-noise setting and aligned reference in the stock adversarial toy."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import fmean

from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS, HERE, PRODUCT, read, run_fits, save

LOW, HIGH, NULL, BASE = 'shared-bilinear-s03','shared-bilinear','shared-bilinear-null-s03','baseline'
ARMS = {k:(k,448) for k in (LOW,HIGH,NULL,BASE)}
DEV = (35107,35221)
FRESH = (38113,38239,38351,38461,38569)


def phase(folder,seeds):
    run_fits(folder,list(ARMS),seeds,ARMS,located=True)
    rows={a:{(s,e):read(folder/e/a/f'{s}.json') for e in EFFECTS for s in seeds} for a in ARMS}
    out={}
    for a,fits in rows.items():
        per_seed={}
        for s in seeds:
            for e in EFFECTS:
                row,other=fits[s,e],rows[LOW][s,e]
                assert (row['data_sha256'],row['train_norm'])==(other['data_sha256'],other['train_norm'])
                assert abs(row['actual_sigma']-(.03 if a in (LOW,NULL) else .15))<1e-7
            scores={e:fits[s,e]['score'] for e in EFFECTS}
            stats=dict(effects=scores,score=fmean(scores.values()))
            if a!=BASE:
                stats.update(progress=fits[s,'quadrant']['reference_gradient']['progress_cosine'],
                             mask_drop=fits[s,'quadrant']['mask_swap']['drop'])
            per_seed[s]=stats
        out[a]=dict(score=fmean(v['score'] for v in per_seed.values()),seeds=per_seed,
                    effects={e:fmean(v['effects'][e] for v in per_seed.values()) for e in EFFECTS})
    return out


def main(folder,shams):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit=read(shams)
    for n in ('toy.py','located_score.py','located_shams.py'):
        if digest(HERE/n)!=audit['source'][n]:raise ValueError('The audited scoring code differs')
    assert not set(FRESH)&(set(audit['seeds'])|set(DEV))
    files=[HERE/n for n in ('reference_noise_screen.py','effect_trials.py','toy.py','located_score.py','located_archive.py',
                            'shared_displacement_probe.py','reference_gradient.py','reachability_screen.py')]
    files.extend(PRODUCT/n for n in ('lumen_studio_scoped/training.py','lumen_studio/shared_displacement.py',
                                     'lumen_studio/comparison.py','lumen_studio/particles.py','lumen_studio/backends/anima.py'))
    spec=dict(primary=PROTOCOL,arms=ARMS,effects=EFFECTS,dev=DEV,fresh=FRESH,sham_audit=digest(shams),
              screen='On both dev seeds: mean >=80, quadrant >=70, constant >=85, quadrant >=15 above high noise AND shuffled, mask permutation drop >15, progress cosine >.2',
              confirmation='Mean >=95 across five fresh seeds and >=4 seed wins over every matched control',
              source={str(p.relative_to(PRODUCT)):digest(p) for p in files})
    p=folder/'protocol.json'
    if p.is_file() and read(p)!=json.loads(json.dumps(spec)):raise ValueError('Sealed noise study differs')
    save(p,spec)
    if (folder/'decision.json').is_file():return
    d=phase(folder,DEV)
    def passes(s):
        r=d[LOW]['seeds'][s]
        q=r['effects']['quadrant']
        return (r['score']>=80 and q>=70 and r['effects']['constant']>=85 and r['mask_drop']>15 and r['progress']>.2
                and all(q-d[c]['seeds'][s]['effects']['quadrant']>=15 for c in (HIGH,NULL)))
    eligible=all(passes(s) for s in DEV)
    result=dict(screen=d,solved=False,promoted=None,eligible=eligible)
    save(folder/'screen.json',result)
    if eligible:
        fresh=phase(folder/'confirmation',FRESH)
        wins={c:sum(fresh[LOW]['seeds'][s]['score']>fresh[c]['seeds'][s]['score'] for s in FRESH) for c in (HIGH,NULL,BASE)}
        solved=fresh[LOW]['score']>=95 and min(wins.values())>=4
        result.update(confirmation=fresh,wins=wins,solved=solved,promoted=LOW if solved else None)
    save(folder/'decision.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('shams',type=Path)
    a=p.parse_args()
    main(a.folder.resolve(),a.shams.resolve())

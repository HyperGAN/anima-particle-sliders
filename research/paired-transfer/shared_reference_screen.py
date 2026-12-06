"""Cross a shared neutral-caption edit with a reference-conditioned paired critic."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import fmean
from safetensors import safe_open

from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS, HERE, PRODUCT, read, run_fits, save

ALIGNED, NULL, BASE, DIAG = 'shared-bilinear','shared-bilinear-null','shared-disp-g','shared-disp-oracle'
GAN = {a:(a,448) for a in (ALIGNED,NULL,BASE)}
DEV = (22003,33427,33547)
FRESH = (37117,37223,37337,37447,37549)


def phase(folder,seeds,arms):
    run_fits(folder,list(arms),seeds,arms,located=True)
    rows={a:{(s,e):read(folder/e/a/f'{s}.json') for s in seeds for e in EFFECTS} for a in arms}
    summary={}
    for a,records in rows.items():
        for pair,r in records.items():
            match=rows[ALIGNED][pair]
            assert r['train_norm']==match['train_norm'] and r['data_sha256']==match['data_sha256']
            seed,effect=pair
            raw=folder/effect/a/f'{seed}.weights'/'raw.safetensors'
            with safe_open(raw,framework='pt',device='cpu') as handle:
                meta=json.loads(handle.metadata()['anima'])
                assert meta['architecture']['field_blend']=='shared' and meta['architecture']['edit_before_cast'] and meta['targets']==[]
        effects={e:fmean(records[s,e]['score'] for s in seeds) for e in EFFECTS}
        summary[a]=dict(score=fmean(effects.values()),effects=effects,
                        seed_means={s:fmean(records[s,e]['score'] for e in EFFECTS) for s in seeds},
                        mask_drop=fmean(records[s,'quadrant']['mask_swap']['drop'] for s in seeds))
        if a!=DIAG:
            summary[a]['gradient_progress']=fmean(records[s,'quadrant']['reference_gradient']['progress_cosine'] for s in seeds)
    return summary


def main(folder,shams):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit=read(shams)
    for name in ('located_score.py','located_shams.py','toy.py'):
        if digest(HERE/name)!=audit['source'][name]:raise ValueError('Frozen score code differs')
    assert not set(FRESH)&(set(DEV)|set(audit['seeds']))
    files=[HERE/name for name in ('shared_reference_screen.py','reachability_screen.py','effect_trials.py','located_score.py',
                                  'located_archive.py','reference_gradient.py','shared_displacement_probe.py','toy.py')]
    files.extend(PRODUCT/name for name in ('lumen_studio_scoped/training.py','lumen_studio/comparison.py','lumen_studio/particles.py',
                                           'lumen_studio/shared_displacement.py','lumen_studio/backends/anima.py'))
    dev_arms=GAN|{DIAG:(DIAG,512)}
    protocol=dict(primary=PROTOCOL,dev=DEV,fresh=FRESH,effects=EFFECTS,arms=dev_arms,shams=digest(shams),
                  screen='mean >=85, quadrant >=75, quadrant >=15 and context >=10 over site-shuffled, mask permutation drop >15 and critic progress >.25',
                  confirmation='stock adversarial five fresh seed mean >=95 and >=4 seed wins over each of both same-G controls',
                  source={str(p.relative_to(PRODUCT)):digest(p) for p in files})
    p=folder/'protocol.json'
    if p.exists() and read(p)!=json.loads(json.dumps(protocol)):raise ValueError('Sealed protocol differs')
    save(p,protocol)
    if (folder/'decision.json').exists():return
    dev=phase(folder,DEV,dev_arms)
    a,b=dev[ALIGNED],dev[NULL]
    advance=(a['score']>=85 and a['effects']['quadrant']>=75 and a['effects']['quadrant']-b['effects']['quadrant']>=15
             and a['effects']['context']-b['effects']['context']>=10 and a['mask_drop']>15 and a['gradient_progress']>.25)
    decision=dict(screen=dev,eligible=advance,solved=False,promoted=None)
    save(folder/'screen.json',decision)
    if advance:
        fresh=phase(folder/'confirmation',FRESH,GAN)
        wins={c:sum(fresh[ALIGNED]['seed_means'][s]>fresh[c]['seed_means'][s] for s in FRESH) for c in (NULL,BASE)}
        solved=fresh[ALIGNED]['score']>=95 and min(wins.values())>=4
        decision.update(confirmation=fresh,wins=wins,solved=solved,promoted=ALIGNED if solved else None)
    save(folder/'decision.json',decision)
    print(json.dumps(decision),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('shams',type=Path)
    args=p.parse_args()
    main(args.folder.resolve(),args.shams.resolve())

"""Fresh native generator fits with or without an even learned pair comparison."""
import argparse
import fcntl
from pathlib import Path
from statistics import fmean

from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS, HERE, PRODUCT, read, run_fits, save
from lumen_studio.even_pair import MODES

MAIN, ODD, SHUFFLED = MODES
ARMS = {name:(name,448) for name in MODES}
DEV = (45107,45233)
FRESH = (48109,48221,48337,48449,48563)


def phase(folder,seeds):
    run_fits(folder,list(ARMS),seeds,ARMS,located=True)
    result = {}
    for arm in ARMS:
        by_seed = {}
        for s in seeds:
            scores = {}
            for effect in EFFECTS:
                fit = folder/effect/arm/f'{s}.json'
                row = read(fit)
                base = read(folder/effect/MAIN/f'{s}.json')
                assert row['actual_sigma']==.03 and row['train_norm']==base['train_norm'] and row['data_sha256']==base['data_sha256']
                assert row['training_method']=='stock-unified_v17' and row['protocol']==PROTOCOL
                raw = read(fit.with_suffix('.weights')/'raw.engine.json')
                assert raw['weights']=='live' and raw['completed_steps']==448
                assert all(digest(fit.with_suffix('.weights')/k)==v for k,v in row['archive'].items())
                scores[effect] = row['score']
            by_seed[s] = dict(score=fmean(scores.values()),effects=scores)
        result[arm] = dict(score=fmean(v['score'] for v in by_seed.values()),seeds=by_seed,
                           effects={e:fmean(v['effects'][e] for v in by_seed.values()) for e in EFFECTS})
    return result


def main(folder,shams):
    folder.mkdir(exist_ok=True,parents=True)
    lock=(folder/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit=read(shams)
    for name in ('toy.py','located_score.py','located_shams.py'):
        assert digest(HERE/name)==audit['source'][name]
    assert not set(FRESH)&(set(DEV)|set(audit['seeds']))
    files=[HERE/name for name in ('feature_parity_screen.py','effect_trials.py','located_score.py','located_archive.py','reference_gradient.py','shared_displacement_probe.py','reachability_screen.py','toy.py')]
    files += [PRODUCT/name for name in ('lumen_studio/even_pair.py','lumen_studio/particles.py','lumen_studio_scoped/training.py','lumen_studio_scoped/policy.py','lumen_studio/shared_displacement.py','lumen_studio/backends/anima.py')]
    spec=dict(primary=PROTOCOL,dev=list(DEV),fresh=list(FRESH),arms=ARMS,effects=EFFECTS,sigma=.03,
              selection='Run fresh end-to-end fits directly. A frozen discriminator need not peak at the target. Both development seeds require mean >=80, quadrant >=70, and advantages >=15 quadrant and >=10 mean over both controls. Fresh mean >=95 with >=4/5 wins over each control.',
              source={str(f.relative_to(PRODUCT)):digest(f) for f in files},shams=digest(shams))
    import json
    path=folder/'protocol.json'
    if path.exists() and read(path)!=json.loads(json.dumps(spec)):raise ValueError('Sealed feature-parity protocol differs')
    save(path,spec)
    if (folder/'decision.json').exists():return
    rows=phase(folder,DEV)
    def passes(s):
        a=rows[MAIN]['seeds'][s]
        return a['score']>=80 and a['effects']['quadrant']>=70 and all(
            a['score']-rows[c]['seeds'][s]['score']>=10 and a['effects']['quadrant']-rows[c]['seeds'][s]['effects']['quadrant']>=15 for c in (ODD,SHUFFLED))
    eligible=all(passes(s) for s in DEV)
    outcome=dict(screen=rows,eligible=eligible,solved=False,promoted=None)
    save(folder/'screen.json',outcome)
    if eligible:
        fresh=phase(folder/'confirmation',FRESH)
        wins={c:sum(fresh[MAIN]['seeds'][s]['score']>fresh[c]['seeds'][s]['score'] for s in FRESH) for c in (ODD,SHUFFLED)}
        solved=fresh[MAIN]['score']>=95 and min(wins.values())>=4
        outcome.update(confirmation=fresh,wins=wins,solved=solved,promoted=MAIN if solved else None)
    save(folder/'decision.json',outcome)
    print(outcome,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('shams',type=Path)
    args=p.parse_args()
    main(args.folder.resolve(),args.shams.resolve())

"""Fresh G/D fits conditional on the independently measured field-teaching check."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import fmean
from time import sleep

from lumen_studio.edit_coordinate_critic import MODES
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS,HERE,PRODUCT,read,run_fits,save

MAIN,ABS,NULL=MODES
WIDE='shared-bilinear'
ARMS={k:(k,448) for k in (*MODES,WIDE)}
DEV=(22003,)
FRESH=(49103,49211,49319,49433,49547)


def phase(folder,seeds):
    run_fits(folder,list(ARMS),seeds,ARMS,located=True)
    results={}
    for arm in ARMS:
        per_seed={}
        for seed in seeds:
            scores={}
            for effect in EFFECTS:
                path=folder/effect/arm/f'{seed}.json';row=read(path);base=read(folder/effect/MAIN/f'{seed}.json')
                assert row['data_sha256']==base['data_sha256'] and row['train_norm']==base['train_norm']
                assert row['actual_sigma']==.15 and row['training_method']=='stock-unified_v17' and row['protocol']==PROTOCOL
                weights=path.with_suffix('.weights');raw=read(weights/'raw.engine.json')
                assert raw['weights']=='live' and raw['completed_steps']==448
                assert all(digest(weights/k)==v for k,v in row['archive'].items())
                if arm in MODES:
                    from safetensors import safe_open
                    g=row['geometry'];assert g['critic']=='per-site-quadratic' and g['coordinate_mode']==arm
                    with safe_open(weights/'critic.safetensors',framework='pt') as saved:
                        assert abs(saved.get_tensor('feature_scale').item()-g['feature_scale'])<1e-6
                    assert g['training_edit_rms']==base['geometry']['training_edit_rms']
                scores[effect]=row['score']
            per_seed[seed]=dict(effects=scores,score=fmean(scores.values()))
        results[arm]=dict(score=fmean(r['score'] for r in per_seed.values()),seeds=per_seed,
                          effects={e:fmean(r['effects'][e] for r in per_seed.values()) for e in EFFECTS})
    return results


def main(folder,shams,direction):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name in ('toy.py','located_score.py','located_shams.py'):
        assert digest(HERE/name)==read(shams)['source'][name]
    assert not set(FRESH)&(set(DEV)|set(read(shams)['seeds'])|{44101})
    files=[HERE/name for name in ('edit_coordinate_screen.py','effect_trials.py','located_archive.py','located_score.py','toy.py','reference_gradient.py','shared_displacement_probe.py','reachability_screen.py')]
    files += [PRODUCT/name for name in ('lumen_studio/edit_coordinate_critic.py','lumen_studio_scoped/policy.py','lumen_studio_scoped/training.py','lumen_studio/comparison.py','lumen_studio/particles.py','lumen_studio/shared_displacement.py')]
    spec=dict(primary=PROTOCOL,dev=DEV,fresh=FRESH,effects=EFFECTS,arms=ARMS,diagnostic_protocol=digest(direction/'protocol.json'),shams=digest(shams),
              rule='Only after the specified teaching test clears. Development mean >=75 and >=10 points ahead of each control. Fresh mean >=95 and at least four wins out of five over every control.',
              source={str(p.relative_to(PRODUCT)):digest(p) for p in files})
    proto=folder/'protocol.json'
    if proto.exists() and read(proto)!=json.loads(json.dumps(spec)):raise ValueError('Different edit-coordinate stock protocol')
    save(proto,spec)
    if (folder/'decision.json').exists():return
    while not (direction/'decision.json').exists():sleep(10)
    if not read(direction/'decision.json')['eligible']:
        save(folder/'decision.json',dict(prerequisite_passed=False,solved=False,promoted=None));return
    dev=phase(folder,DEV)
    eligible=dev[MAIN]['score']>=75 and all(dev[MAIN]['score']-dev[a]['score']>=10 for a in (ABS,NULL,WIDE))
    outcome=dict(screen=dev,prerequisite_passed=True,eligible=eligible,solved=False,promoted=None)
    save(folder/'screen.json',outcome)
    if eligible:
        fresh=phase(folder/'confirmation',FRESH)
        wins={a:sum(fresh[MAIN]['seeds'][s]['score']>fresh[a]['seeds'][s]['score'] for s in FRESH) for a in (ABS,NULL,WIDE)}
        solved=fresh[MAIN]['score']>=95 and min(wins.values())>=4
        outcome.update(confirmation=fresh,wins=wins,solved=solved,promoted=MAIN if solved else None)
    save(folder/'decision.json',outcome)
    print(outcome,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('folder','shams','direction'):p.add_argument(k,type=Path)
    a=p.parse_args();main(a.folder.resolve(),a.shams.resolve(),a.direction.resolve())

"""Test Neon's upstream neutral-caption rewrite on the frozen, sham-validated toy."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from statistics import fmean

from reachability_screen import EFFECTS, HERE, PRODUCT, REFERENCE, read, run_fits, save, summarize
from located_score import PROTOCOL

CONTROL = 'pos-seq-448'
CANDIDATE = 'caption-input'
ARMS = {REFERENCE:('baseline',448), CONTROL:('pos-seq',448), CANDIDATE:(CANDIDATE,448)}
# First two development seeds connect earlier v1 experiments to the new study.
DEV = (9103, 10331, 18637, 18749)
FRESH = (19739, 19913, 20023, 20161, 20287)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def phase(folder, seeds):
    run_fits(folder, list(ARMS), seeds, ARMS, located=True)
    ranks = summarize(folder, list(ARMS), seeds)
    by_control = {}
    for arm in (REFERENCE,CONTROL):
        diff = {s:ranks[CANDIDATE]['seed_delta'][s]-ranks[arm]['seed_delta'][s] for s in seeds}
        by_control[arm] = dict(delta=fmean(diff.values()),seed_deltas=diff,wins=sum(v>0 for v in diff.values()))
    sensitivity = fmean(read(folder/'quadrant'/CANDIDATE/f'{s}.json')['trained_permutation']['fraction_of_teacher_change']
                        for s in seeds)
    return dict(ranking=ranks,matched=by_control,mean_quadrant_permutation_sensitivity=sensitivity)


def main(folder, validation):
    folder.mkdir(parents=True,exist_ok=True)
    lock = (folder/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit = read(validation)
    if audit['protocol'] != PROTOCOL or len(audit['rows']) != 3:
        raise ValueError('Missing independent sham audit')
    for name,sha in audit['source'].items():
        if digest(HERE/name) != sha:
            raise ValueError(f'Code differs from audited version: {name}')
    for row in audit['rows']:
        for case in row['effects'].values():
            assert case['exact']==100 and case['off']==0 and case['mixed_inside']<.002
        assert row['effects']['quadrant']['mixed_outside']<.002 and max(row['sham_means'].values())<90
    assert not (set(audit['seeds']) & (set(DEV)|set(FRESH)) or set(DEV)&set(FRESH))
    src = [HERE/f for f in ('effect_trials.py','toy.py','located_score.py','located_archive.py','located_screen.py',
                            'reachability_screen.py','caption_order_probe.py')]
    src.extend(PRODUCT/f for f in ('lumen_studio/comparison.py','lumen_studio/particles.py','lumen_studio_scoped/training.py'))
    spec=dict(primary=PROTOCOL,independent_sham_audit=digest(validation),arms=ARMS,dev=DEV,fresh=FRESH,effects=EFFECTS,
              screen='mean improvement >=3 over both controls; at least 3/4 wins vs both',
              confirmation='mean improvement >=3 over both controls; at least 4/5 wins vs both; mean quadrant permutation response >1% of teacher',
              solved='mean held-out primary >=95 over five fresh backbones and all three effects after confirmation',
              source={str(f.relative_to(PRODUCT)):digest(f) for f in src})
    protocol=folder/'protocol.json'
    if protocol.exists() and read(protocol)!=json.loads(json.dumps(spec)):
        raise ValueError('Sealed cycle changed')
    save(protocol,spec)
    if (folder/'decision.json').exists():
        return
    dev=phase(folder,DEV)
    eligible=all(v['delta']>=3 and v['wins']>=3 for v in dev['matched'].values())
    decision=dict(screen=dev,eligible=eligible,promoted=None,solved=False)
    save(folder/'screen.json',decision)
    if eligible:
        fresh=phase(folder/'confirmation',FRESH)
        decision['confirmation']=fresh
        if all(v['delta']>=3 and v['wins']>=4 for v in fresh['matched'].values()) and fresh['mean_quadrant_permutation_sensitivity']>.01:
            decision.update(promoted=CANDIDATE,solved=fresh['ranking'][CANDIDATE]['score']>=95)
    save(folder/'decision.json',decision)
    print(json.dumps(decision),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('validation',type=Path)
    a=p.parse_args()
    main(a.folder.resolve(),a.validation.resolve())

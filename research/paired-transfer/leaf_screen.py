"""Test the learned spatial leaf patterns on the current located-effect benchmark."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import fmean

from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS, HERE, PRODUCT, read, run_fits, save

ALIGNED, NULL, BASE = 'leaf-route', 'leaf-route-null', 'baseline'
DEV = (22003, 33427, 33547)
FRESH = (34127, 34231, 34337, 34439, 34549)
DIAGNOSTIC = {ALIGNED:('leaf-oracle',512), NULL:('leaf-null-oracle',512)}
GAN = {name:(name,448) for name in (ALIGNED,NULL,BASE)}


def phase(folder, arms, seeds, effects):
    run_fits(folder,list(arms),seeds,arms,located=True,effects=effects)
    rows = {arm:{(s,e):read(folder/e/arm/f'{s}.json') for s in seeds for e in effects} for arm in arms}
    out = {}
    for arm, fits in rows.items():
        for pair,row in fits.items():
            other = rows[ALIGNED][pair]
            if (row['train_norm'],row['data_sha256']) != (other['train_norm'],other['data_sha256']):
                raise ValueError('Unmatched training or evaluation scenes')
        out[arm] = dict(score=fmean(r['score'] for r in fits.values()),
                        effects={e:fmean(fits[s,e]['score'] for s in seeds) for e in effects},
                        seeds={str(s):fmean(fits[s,e]['score'] for e in effects) for s in seeds})
    return out


def main(folder, shams, information):
    folder.mkdir(parents=True,exist_ok=True)
    lock = (folder/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit = read(shams)
    for name in ('toy.py','located_score.py','located_shams.py'):
        if digest(HERE/name) != audit['source'][name]:
            raise ValueError('The audited scoring code differs')
    evidence = read(information)
    assert sum(r['methods']['paired-fields']['exact_masks'] for r in evidence['rows']) == 380
    assert sum(r['methods']['unrelated-fields']['exact_masks'] for r in evidence['rows']) == 26
    known = set(DEV) | set(audit['seeds']) | {r['seed'] for r in evidence['rows']}
    assert not set(FRESH)&known
    files = [HERE/n for n in ('leaf_screen.py','effect_trials.py','leaf_gradient.py','located_score.py','toy.py',
                              'reachability_screen.py','located_archive.py')]
    files.extend(PRODUCT/n for n in ('lumen_studio/leaf_router.py','lumen_studio/particles.py','lumen_studio/comparison.py',
                                      'lumen_studio_scoped/training.py','lumen_studio/backends/anima.py'))
    protocol = dict(primary=PROTOCOL,dev=DEV,fresh=FRESH,effects=EFFECTS,diagnostic=DIAGNOSTIC,arms=GAN,
                    phase_effects={'diagnostic':['quadrant'],'screen':['quadrant'],'confirmation':EFFECTS},
                    sham_audit=digest(shams),field_information=digest(information),
                    stage0='Mean quadrant >=65 and mean advantage >=25 over shuffle on three development seeds; independent supervised starts',
                    stage1='Stock adversarial quadrant mean >=75 and advantage >=20 over shuffle on three development seeds',
                    solution='All three effects on five fresh seeds, stock adversarial mean >=95 and >=4 wins over each control',
                    source={str(p.relative_to(PRODUCT)):digest(p) for p in files})
    path = folder/'protocol.json'
    if path.exists() and read(path)!=json.loads(json.dumps(protocol)):
        raise ValueError('Sealed search protocol differs')
    save(path,protocol)
    if (folder/'decision.json').is_file():
        return
    diag = phase(folder/'diagnostic',DIAGNOSTIC,DEV,('quadrant',))
    go = diag[ALIGNED]['score']>=65 and diag[ALIGNED]['score']-diag[NULL]['score']>=25
    result = dict(diagnostic=diag,diagnostic_eligible=go,solved=False,promoted=None)
    save(folder/'diagnostic.json',result)
    if go:
        screen = phase(folder/'adversarial',GAN,DEV,('quadrant',))
        advance = screen[ALIGNED]['score']>=75 and screen[ALIGNED]['score']-screen[NULL]['score']>=20
        result.update(screen=screen,eligible=advance)
        save(folder/'screen.json',result)
        if advance:
            fresh = phase(folder/'confirmation',GAN,FRESH,EFFECTS)
            wins = {c:sum(fresh[ALIGNED]['seeds'][str(s)]>fresh[c]['seeds'][str(s)] for s in FRESH) for c in (NULL,BASE)}
            solved = fresh[ALIGNED]['score']>=95 and min(wins.values())>=4
            result.update(confirmation=fresh,wins=wins,solved=solved,promoted=ALIGNED if solved else None)
    save(folder/'decision.json',result)
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('folder','shams','information'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    main(args.folder.resolve(),args.shams.resolve(),args.information.resolve())

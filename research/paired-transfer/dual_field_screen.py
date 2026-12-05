"""Test learned spatial mixing of a caption-edited frozen field and exact neutral field."""
from pathlib import Path
import argparse
import fcntl
import json

from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS, HERE, PRODUCT, REFERENCE, read, run_fits, save, summarize

SPATIAL, GLOBAL, ORACLE = 'dual-spatial','dual-global','dual-oracle'
CANDIDATES = {REFERENCE:('baseline',448),SPATIAL:(SPATIAL,448),GLOBAL:(GLOBAL,448)}
SCREEN = (22003,)
FRESH = (22853,22993,23099,23201,23333)


def quadrant(folder, arm, seeds):
    from statistics import fmean
    rows = [read(folder/'quadrant'/arm/f'{s}.json') for s in seeds]
    return dict(score=fmean(r['score'] for r in rows),
                in_region=fmean(r['diagnostics']['selected']['output_energy_in_region'] for r in rows))


def main(folder, audit):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    validation=read(audit)
    if validation['protocol']!=PROTOCOL or len(validation['rows'])!=3:
        raise ValueError('Missing prospective v2 sham controls')
    for file,sha in validation['source'].items():
        if digest(HERE/file)!=sha:
            raise ValueError(f'Sham suite source differs: {file}')
    assert not set(validation['seeds']) & (set(SCREEN)|set(FRESH))
    for r in validation['rows']:
        assert max(r['sham_means'].values())<90 and r['effects']['quadrant']['mixed_outside']<.002
    arms=dict(CANDIDATES)|{ORACLE:(ORACLE,512)}
    files=[HERE/n for n in ('dual_field_screen.py','located_score.py','effect_trials.py','toy.py',
                            'located_archive.py','caption_order_probe.py','reachability_screen.py')]
    files.extend(PRODUCT/n for n in ('lumen_studio/comparison.py','lumen_studio/particles.py','lumen_studio_scoped/training.py'))
    spec=dict(primary=PROTOCOL,sham_audit_sha256=digest(audit),arms=arms,dev=SCREEN,fresh=FRESH,effects=EFFECTS,
              source={str(f.relative_to(PRODUCT)):digest(f) for f in files},
              screen='spatial mean >=90; quadrant >=85; spatial exceeds global on quadrant by >15 and on in-region energy; constant/context within 2 points of global',
              confirm='mean >=95 on five new seeds; >=4 paired seed wins vs both baseline and global; quadrant delta >15 vs global; independent localization increases',
              diagnostic='512 supervised native-velocity MSE updates on the spatial architecture; cannot promote',
              generator='learned neutral-caption MLP with one routed cycle28 residual; two frozen evaluations; mean-logit global ablation with identical parameters')
    path=folder/'protocol.json'
    if path.exists() and read(path)!=json.loads(json.dumps(spec)):
        raise ValueError('Sealed dual-field protocol changed')
    save(path,spec)
    if (folder/'decision.json').is_file():
        return
    run_fits(folder,list(arms),SCREEN,arms,located=True)
    summary=summarize(folder,list(arms),SCREEN)
    q={arm:quadrant(folder,arm,SCREEN) for arm in arms}
    deltas=summary[SPATIAL]['effect_delta']
    eligible=(summary[SPATIAL]['score']>=90 and q[SPATIAL]['score']>=85
              and q[SPATIAL]['score']-q[GLOBAL]['score']>15 and q[SPATIAL]['in_region']>q[GLOBAL]['in_region']
              and all(deltas[e]-summary[GLOBAL]['effect_delta'][e]>=-2 for e in ('constant','context')))
    result=dict(screen=summary,quadrant=q,eligible=eligible,promoted=None,solved=False)
    save(folder/'screen.json',result)
    if eligible:
        dest=folder/'confirmation'
        run_fits(dest,list(CANDIDATES),FRESH,CANDIDATES,located=True)
        ranks=summarize(dest,list(CANDIDATES),FRESH)
        fresh_q={arm:quadrant(dest,arm,FRESH) for arm in CANDIDATES}
        wins={a:sum(ranks[SPATIAL]['seed_delta'][s]>ranks[a]['seed_delta'][s] for s in FRESH) for a in (GLOBAL,REFERENCE)}
        solved=(ranks[SPATIAL]['score']>=95 and min(wins.values())>=4 and
                fresh_q[SPATIAL]['score']-fresh_q[GLOBAL]['score']>15 and fresh_q[SPATIAL]['in_region']>fresh_q[GLOBAL]['in_region'])
        result.update(confirmation=ranks,confirmation_quadrant=fresh_q,wins=wins,solved=solved,promoted=SPATIAL if solved else None)
    save(folder/'decision.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('audit',type=Path)
    args=parser.parse_args()
    main(args.folder.resolve(),args.audit.resolve())

"""Test whether a newly initialized neutral-caption gate learns the spatial slider effect."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import fmean

from lumen_studio.coordinate_gate import MODES
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS, HERE, PRODUCT, read, run_fits, save

CANDIDATE,DENSE,LINEAR,DONOR=MODES
ARMS={a:(a,448) for a in MODES}
DEV=(46301,46411)
FRESH=(50101,50201,50301,50401,50501)


class DivergedFits(Exception):
    pass


def phase(folder,seeds,arms=ARMS,reference=CANDIDATE,*,record_divergence=False):
    failures=run_fits(folder,list(arms),seeds,arms,located=True,workers=4,record_divergence=record_divergence)
    if failures:
        raise DivergedFits(failures)
    scores={}
    for arm in arms:
        per_seed={}
        for seed in seeds:
            rows={}
            for e in EFFECTS:
                f=folder/e/arm/f'{seed}.json';r=read(f);base=read(folder/e/reference/f'{seed}.json')
                assert r['protocol']==PROTOCOL and r['actual_sigma']==.03 and r['training_method']=='stock-unified_v17'
                assert (r['data_sha256'],r['train_norm'])==(base['data_sha256'],base['train_norm'])
                meta=r['coordinate_gate'];assert meta['batch']==8 and meta['row_exposures']==3584 and 0<meta['nonzero']<=64
                assert abs(sum(meta['weights'])-64)<1e-3 and all(w>=0 for w in meta['weights'])
                for name,h in r['archive'].items():assert digest(f.with_suffix('.weights')/name)==h
                rows[e]=r
            eff={e:rows[e]['score'] for e in EFFECTS}
            per_seed[seed]=dict(effects=eff,score=fmean(eff.values()),inside=rows['quadrant']['diagnostics']['selected']['output_energy_in_region'],support=rows['quadrant']['coordinate_gate']['nonzero'],mask_swap_drop=rows['quadrant']['mask_swap']['drop'])
        scores[arm]=dict(score=fmean(d['score'] for d in per_seed.values()),effects={e:fmean(d['effects'][e] for d in per_seed.values()) for e in EFFECTS},seeds=per_seed)
    return scores


def main(folder,shams,credit):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert read(credit)['eligible'] and not set(DEV)&set(FRESH)
    for n in ('toy.py','located_score.py','located_shams.py'):assert digest(HERE/n)==read(shams)['source'][n]
    files=[HERE/n for n in ('coordinate_gate_screen.py','effect_trials.py','located_score.py','located_archive.py','reachability_screen.py','shared_displacement_probe.py','toy.py')]
    files.extend(PRODUCT/n for n in ('lumen_studio/coordinate_gate.py','lumen_studio_scoped/training.py','lumen_studio/particles.py','lumen_studio/comparison.py','lumen_studio/backends/anima.py'))
    spec=dict(primary=PROTOCOL,arms=ARMS,effects=EFFECTS,dev=DEV,fresh=FRESH,credit=digest(credit),shams=digest(shams),
              training='448 stock updates, batch 8, sigma .03, network LR .003, critic LR .009 and bank LR .03. A simplex projection permits coordinate weights to become exactly zero. No extra regularizer or supervised initialization.',
              selection='Both dev seeds: mean >=80, quadrant >=70, in-region energy >=.70, quadrant >=15 over dense and donor, context >=10 above donor. Report separate no-square linear control. Five fresh seeds: mean >=95 and >=4 wins over dense and donor.',
              source={str(p.relative_to(PRODUCT)):digest(p) for p in files})
    dest=folder/'protocol.json'
    if dest.exists() and read(dest)!=json.loads(json.dumps(spec)):raise ValueError('Coordinate gate protocol differs')
    save(dest,spec)
    if (folder/'decision.json').exists():return
    rows=phase(folder,DEV)
    def qualifies(seed):
        a=rows[CANDIDATE]['seeds'][seed];q=a['effects']['quadrant']
        return (a['score']>=80 and q>=70 and a['inside']>=.70 and all(q-rows[c]['seeds'][seed]['effects']['quadrant']>=15 for c in (DENSE,DONOR))
                and a['effects']['context']-rows[DONOR]['seeds'][seed]['effects']['context']>=10)
    advance=all(qualifies(s) for s in DEV);result=dict(screen=rows,eligible=advance,solved=False,promoted=None);save(folder/'screen.json',result)
    if advance:
        fresh=phase(folder/'confirmation',FRESH)
        wins={a:sum(fresh[CANDIDATE]['seeds'][s]['score']>fresh[a]['seeds'][s]['score'] for s in FRESH) for a in (DENSE,LINEAR,DONOR)}
        solved=fresh[CANDIDATE]['score']>=95 and min(wins[a] for a in (DENSE,DONOR))>=4
        result.update(confirmation=fresh,wins=wins,solved=solved,promoted=CANDIDATE if solved else None)
    save(folder/'decision.json',result);print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('folder','shams','credit'):p.add_argument(k,type=Path)
    args=p.parse_args();main(args.folder.resolve(),args.shams.resolve(),args.credit.resolve())

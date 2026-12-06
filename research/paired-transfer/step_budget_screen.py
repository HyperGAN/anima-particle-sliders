"""Study shared generator learning rate, batch size and conditioning under the native game."""
import argparse
import fcntl
import json
import math
from pathlib import Path
from statistics import fmean

from lumen_studio.toy_step_budget import PROFILES
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS, HERE, PRODUCT, read, run_fits, save

FAST,DONOR,SLOW,SMALL=PROFILES
ARMS={k:(k,448) for k in PROFILES}
DEV=(46103,46219)
FRESH=(47111,47221,47339,47441,47563)


def phase(folder,seeds):
    run_fits(folder,list(ARMS),seeds,ARMS,located=True,workers=4)
    scores={}
    for arm in ARMS:
        per_seed={}
        for seed in seeds:
            rows={}
            for effect in EFFECTS:
                f=folder/effect/arm/f'{seed}.json';r=read(f);base=read(folder/effect/FAST/f'{seed}.json')
                assert (r['data_sha256'],r['train_norm'])==(base['data_sha256'],base['train_norm'])
                assert r['protocol']==PROTOCOL and r['training_method']=='stock-unified_v17' and r['actual_sigma']==.15
                law=PROFILES[arm];trace=r['optimization'];same=base['optimization']
                assert trace['initial_sha256']==same['initial_sha256'] and trace['batch_size']==law.batch
                assert trace['g_row_exposures']==trace['d_row_exposures']==448*law.batch
                for role,lr in [('network',law.network_lr),('critic',.009),('bank',.03)]:
                    assert set(trace['initial_rates'])=={'network','critic','bank'}
                    assert all(math.isclose(v,lr,rel_tol=1e-7) for v in trace['initial_rates'][role])
                for name,sha in r['archive'].items():assert digest(f.with_suffix('.weights')/name)==sha
                rows[effect]=r
            by_effect={e:rows[e]['score'] for e in EFFECTS}
            per_seed[seed]=dict(effects=by_effect,score=fmean(by_effect.values()),unit_gain=rows['constant']['diagnostics']['unit']['median_projected_gain'],
                                mask_drop=rows['quadrant']['mask_swap']['drop'],quadrant_energy=rows['quadrant']['diagnostics']['selected']['output_energy_in_region'])
        scores[arm]=dict(seeds=per_seed,score=fmean(d['score'] for d in per_seed.values()),effects={e:fmean(d['effects'][e] for d in per_seed.values()) for e in EFFECTS})
    return scores


def run(folder,shams):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for n in ('toy.py','located_score.py','located_shams.py'):assert digest(HERE/n)==read(shams)['source'][n]
    assert not set(FRESH)&(set(DEV)|set(read(shams)['seeds']))
    files=[HERE/n for n in ('step_budget_screen.py','effect_trials.py','located_score.py','toy.py','located_archive.py','shared_displacement_probe.py','reachability_screen.py')]
    files.extend(PRODUCT/n for n in ('lumen_studio/toy_step_budget.py','lumen_studio/shared_displacement.py','lumen_studio/particles.py','lumen_studio_scoped/training.py','lumen_studio/comparison.py'))
    spec=dict(primary=PROTOCOL,arms=ARMS,dev=DEV,fresh=FRESH,effects=EFFECTS,profiles={k:vars(v) for k,v in PROFILES.items()},
              comparisons='All arms use the same fresh N(0,.05) displacement and fixed physical D and bank rates. Batch 16 sees eight times as many row exposures as batch two at equal 448 optimizer updates.',
              selection='Both seeds mean >=80, constant >=85, constant unit gain .7..1.3, quadrant >=70 with >=15 over donor and mask permutation drop >15, mean >=15 over slow. Five fresh seed mean >=95 and at least four wins over both donor and slow. Report small-batch comparator independently.',
              shams=digest(shams),source={str(p.relative_to(PRODUCT)):digest(p) for p in files})
    path=folder/'protocol.json'
    if path.exists() and read(path)!=json.loads(json.dumps(spec)):raise ValueError('Step-budget protocol changed')
    save(path,spec)
    if (folder/'decision.json').exists():return
    screen=phase(folder,DEV)
    def eligible(s):
        a=screen[FAST]['seeds'][s];e=a['effects']
        return (a['score']>=80 and e['constant']>=85 and .7<=a['unit_gain']<=1.3 and e['quadrant']>=70 and a['mask_drop']>15
                and e['quadrant']-screen[DONOR]['seeds'][s]['effects']['quadrant']>=15 and a['score']-screen[SLOW]['seeds'][s]['score']>=15)
    advance=all(eligible(s) for s in DEV)
    result=dict(screen=screen,eligible=advance,solved=False,promoted=None);save(folder/'screen.json',result)
    if advance:
        fresh=phase(folder/'confirmation',FRESH)
        wins={arm:sum(fresh[FAST]['seeds'][s]['score']>fresh[arm]['seeds'][s]['score'] for s in FRESH) for arm in (DONOR,SLOW,SMALL)}
        solved=fresh[FAST]['score']>=95 and min(wins[k] for k in (DONOR,SLOW))>=4
        result.update(confirmation=fresh,wins=wins,solved=solved,promoted=FAST if solved else None)
    save(folder/'decision.json',result);print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path);parser.add_argument('shams',type=Path)
    args=parser.parse_args();run(args.folder.resolve(),args.shams.resolve())

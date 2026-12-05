"""Test learned caption-position attention against the same parameters with shuffled coordinates."""
import fcntl
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from reachability_screen import EFFECTS, HERE, PRODUCT, REFERENCE, read, run_fits, save, summarize

ARMS = {REFERENCE: ('baseline',448), 'pos-txt-attn':('pos-txt-attn',448),
        'pos-txt-shuf':('pos-txt-shuf',448), 'pos-txt-oracle':('pos-txt-oracle',2048)}
SEEDS = (10331,10457)
FRESH = (12329,12433,12539,12647,12763)

def main(folder, budget_study):
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    paths=[HERE/n for n in ('spatial_text_screen.py','reachability_screen.py','effect_trials.py','toy.py')]
    paths.extend(PRODUCT/n for n in ('lumen_studio/comparison.py','lumen_studio/particles.py','lumen_studio_scoped/training.py'))
    protocol=dict(arms=ARMS, seeds=SEEDS, fresh=FRESH, effects=EFFECTS,
                  score='equal-effect held-out half/full transition, weights 1:2',
                  screen='mean delta >=4, both seeds positive, quadrant aligned minus shuffled >=3, constant and context delta >=-1, quadrant energy fraction >=.45',
                  confirmation='delta >=2.5, 4/5 fresh seed wins, every effect delta >=-1; target confirmed mean score >=95',
                  confirmation_budget='2048 if baseline-2048 advantage in matched budget screen >=4, else 448',
                  source={str(p.relative_to(PRODUCT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    p=folder/'protocol.json'
    if p.exists() and read(p)!=json.loads(json.dumps(protocol)):raise ValueError('Spatial protocol changed')
    save(p,protocol)
    run_fits(folder,list(ARMS),SEEDS,ARMS)
    result=summarize(folder,list(ARMS),SEEDS)
    localization={}
    for name in ARMS:
        rows=[read(folder/'quadrant'/name/f'{s}.json') for s in SEEDS]
        localization[name]={k:statistics.fmean(d['diagnostics']['selected'][k] for d in rows)
                            for k in ('output_energy_in_region','target_energy_in_region','mean_cosine','median_projected_gain')}
    candidate=result['pos-txt-attn']
    eligible=(candidate['delta']>=4 and min(candidate['seed_delta'].values())>0
              and candidate['effect_delta']['quadrant']-result['pos-txt-shuf']['effect_delta']['quadrant']>=3
              and min(candidate['effect_delta'][e] for e in ('constant','context'))>=-1
              and localization['pos-txt-attn']['output_energy_in_region']>=.45)
    decision=dict(screen=result,localization=localization,eligible=eligible,promoted=None,solved=False)
    save(folder/'screen.json',decision)
    if eligible:
        while not (budget_study/'screen.json').is_file():time.sleep(20)
        n=2048 if read(budget_study/'screen.json')['screen']['baseline-2048']['delta']>=4 else 448
        configs={REFERENCE:('baseline',n),'pos-txt-attn':('pos-txt-attn',n)}
        # Place the confirmation in its own directory since the printed baseline label is descriptive of the screen.
        run_fits(folder/'confirmation',list(configs),FRESH,configs)
        confirmed=summarize(folder/'confirmation',list(configs),FRESH)
        decision.update(confirmation=confirmed,confirmation_steps=n)
        row=confirmed['pos-txt-attn']
        if row['delta']>=2.5 and sum(v>0 for v in row['seed_delta'].values())>=4 and min(row['effect_delta'].values())>=-1:
            decision.update(promoted='pos-txt-attn',solved=row['score']>=95)
    save(folder/'decision.json',decision)
    print(json.dumps(decision),flush=True)

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())

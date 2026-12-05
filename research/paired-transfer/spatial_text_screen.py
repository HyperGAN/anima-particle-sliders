"""Test learned caption-position attention against the same parameters with shuffled coordinates."""
import fcntl
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from reachability_screen import EFFECTS, HERE, PRODUCT, REFERENCE, read, run_fits, save, summarize

def main(folder, budget_study, *, caption_order=False):
    if caption_order:
        tested, control, oracle = 'pos-tok-mod','pos-tok-null','pos-tok-oracle'
        seeds, fresh = (14149,14251), (15121,15233,15349,15451,15569)
    else:
        tested, control, oracle = 'pos-txt-attn','pos-txt-shuf','pos-txt-oracle'
        seeds, fresh = (10331,10457), (12329,12433,12539,12647,12763)
    arms = {REFERENCE:('baseline',448), tested:(tested,448), control:(control,448), oracle:(oracle,2048)}
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    paths=[HERE/n for n in ('spatial_text_screen.py','reachability_screen.py','effect_trials.py','toy.py')]
    paths.extend(PRODUCT/n for n in ('lumen_studio/comparison.py','lumen_studio/particles.py','lumen_studio_scoped/training.py'))
    protocol=dict(arms=arms, seeds=seeds, fresh=fresh, effects=EFFECTS,
                  score='equal-effect held-out half/full transition, weights 1:2',
                  screen='mean delta >=4, both seeds positive, quadrant candidate minus position control >=3, constant and context delta >=-1, quadrant energy fraction >=.45',
                  confirmation='delta >=2.5, 4/5 fresh seed wins, every effect delta >=-1; target confirmed mean score >=95',
                  confirmation_budget='2048 if baseline-2048 advantage in matched budget screen >=4, else 448',
                  source={str(p.relative_to(PRODUCT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    if caption_order:
        probe_file = folder/'order-check.json'
        for row in read(probe_file)['rows']:
            assert row['adapters'][tested]['fraction_of_teacher_change'] > .001
            assert row['adapters'][control]['fraction_of_teacher_change'] < .0001
        protocol.update(order_probe_sha256=hashlib.sha256(probe_file.read_bytes()).hexdigest(),
                        control='identical weights with a constant four-coordinate caption position basis',
                        confirmation_budget='448 on both arms')
    p=folder/'protocol.json'
    if p.exists() and read(p)!=json.loads(json.dumps(protocol)):raise ValueError('Spatial protocol changed')
    save(p,protocol)
    run_fits(folder,list(arms),seeds,arms)
    result=summarize(folder,list(arms),seeds)
    localization={}
    for name in arms:
        rows=[read(folder/'quadrant'/name/f'{s}.json') for s in seeds]
        localization[name]={k:statistics.fmean(d['diagnostics']['selected'][k] for d in rows)
                            for k in ('output_energy_in_region','target_energy_in_region','mean_cosine','median_projected_gain')}
    candidate=result[tested]
    eligible=(candidate['delta']>=4 and min(candidate['seed_delta'].values())>0
              and candidate['effect_delta']['quadrant']-result[control]['effect_delta']['quadrant']>=3
              and min(candidate['effect_delta'][e] for e in ('constant','context'))>=-1
              and localization[tested]['output_energy_in_region']>=.45)
    decision=dict(screen=result,localization=localization,eligible=eligible,promoted=None,solved=False)
    save(folder/'screen.json',decision)
    if eligible:
        n=448
        if not caption_order:
            while not (budget_study/'screen.json').is_file():time.sleep(20)
            n=2048 if read(budget_study/'screen.json')['screen']['baseline-2048']['delta']>=4 else 448
        configs={REFERENCE:('baseline',n),tested:(tested,n)}
        # Place the confirmation in its own directory since the printed baseline label is descriptive of the screen.
        run_fits(folder/'confirmation',list(configs),fresh,configs)
        confirmed=summarize(folder/'confirmation',list(configs),fresh)
        decision.update(confirmation=confirmed,confirmation_steps=n)
        row=confirmed[tested]
        if row['delta']>=2.5 and sum(v>0 for v in row['seed_delta'].values())>=4 and min(row['effect_delta'].values())>=-1:
            decision.update(promoted=tested,solved=row['score']>=95)
    save(folder/'decision.json',decision)
    print(json.dumps(decision),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('budget_study',type=Path)
    parser.add_argument('--caption-order',action='store_true')
    args=parser.parse_args()
    main(args.folder.resolve(),args.budget_study.resolve(),caption_order=args.caption_order)

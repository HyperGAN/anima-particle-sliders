"""Screen the budget and position hypotheses against matched controls and a supervised diagnostic."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from neon_search import save

HERE = Path(__file__).resolve().parent
PRODUCT = HERE.parents[1]
EFFECTS = ('quadrant', 'context', 'constant')
SCREEN = (9103, 9209)
FRESH = (11311, 11423, 11549, 11677, 11813)
REFERENCE = 'baseline-448'
ARMS = {REFERENCE: ('baseline', 448), 'pos-seq-448': ('pos-seq', 448),
        'baseline-2048': ('baseline', 2048), 'oracle-l2': ('oracle-l2', 2048)}
CANDIDATES = ('pos-seq-448', 'baseline-2048')

def read(path):
    return json.loads(path.read_text())

def run_fits(directory, arms, seeds, recipes=ARMS):
    jobs = [(e, a, s) for e in EFFECTS for s in seeds for a in arms]
    def work(slot):
        # For each architecture, trained backbones are counterbalanced across physical cards.
        gpu = (slot % 2 + slot // 4) % 2
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=f'{PRODUCT}:/tmp/pgan-libs162-fixed',
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        for effect, name, seed in jobs[slot::8]:
            recipe, steps = recipes[name]
            path = directory / effect / name / f'{seed}.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                with path.with_suffix('.log').open('a') as log:
                    subprocess.run([sys.executable, str(HERE/'effect_trials.py'), '--effect', effect,
                                    '--recipe', recipe, '--seed', str(seed), '--steps', str(steps),
                                    '--extended', '--output', str(path)], check=True, env=env,
                                   cwd=PRODUCT, stdout=log, stderr=log)
            row = read(path)
            assert (row['recipe'], row['effect'], row['seed'], row['steps']) == (recipe, effect, seed, steps)
            assert row['training_method'] == ('supervised-diagnostic' if recipe in ('oracle-l2','pos-txt-oracle') else 'stock-unified_v17')
            print(effect, name, seed, row['score'], flush=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(8)))

def summarize(folder, arms, seeds):
    results = {}
    for name in arms:
        by_seed = {s: [] for s in seeds}
        by_effect = {}
        scores = []
        for effect in EFFECTS:
            values = []
            for seed in seeds:
                def row(arm): return read(folder/effect/arm/f'{seed}.json')
                trial, base = row(name), row(REFERENCE)
                assert trial['data_sha256'] == base['data_sha256'] and trial['train_norm'] == base['train_norm']
                scores.append(trial['score'])
                difference = trial['score'] - base['score']
                by_seed[seed].append(difference)
                values.append(difference)
            by_effect[effect] = statistics.fmean(values)
        results[name] = dict(score=statistics.fmean(scores), delta=statistics.fmean(by_effect.values()),
                             seed_delta={s:statistics.fmean(v) for s,v in by_seed.items()}, effect_delta=by_effect)
    return results

def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
    source = [HERE/n for n in ('reachability_screen.py','effect_trials.py','toy.py')]
    source.extend(PRODUCT/n for n in ('lumen_studio/particles.py','lumen_studio/comparison.py','lumen_studio_scoped/training.py'))
    protocol = dict(arms=ARMS, effects=EFFECTS, screen=SCREEN, fresh=FRESH, oracle='nonpromotable supervised diagnostic',
                    metric='equal-effect mean held-out half/full-dose score (1:2), range 0-100',
                    screen_rule='delta >=4, positive on both seed means, every effect delta >= -1',
                    confirmation_rule='mean delta >=2.5, four of five fresh seed wins, every effect delta >= -1',
                    working_solution='adversarial candidate scores at least 95 on the independent five-seed confirmation mean',
                    source={str(p.relative_to(PRODUCT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source})
    p = folder/'protocol.json'
    if p.exists() and read(p) != json.loads(json.dumps(protocol)):
        raise ValueError('A sealed screen cannot change protocol')
    save(p, protocol)
    run_fits(folder, list(ARMS), SCREEN)
    result = summarize(folder, list(ARMS), SCREEN)
    eligible = [n for n in CANDIDATES if result[n]['delta'] >= 4 and
                min(result[n]['seed_delta'].values()) > 0 and min(result[n]['effect_delta'].values()) >= -1]
    decision = dict(screen=result, eligible=eligible, promoted=None, solved=False)
    save(folder/'screen.json', decision)
    if eligible:
        best = max(eligible, key=lambda n:result[n]['score'])
        run_fits(folder, [REFERENCE, best], FRESH)
        confirmation = summarize(folder, [REFERENCE, best], FRESH)
        decision['confirmation'] = confirmation
        row = confirmation[best]
        if row['delta'] >= 2.5 and sum(x > 0 for x in row['seed_delta'].values()) >= 4 and min(row['effect_delta'].values()) >= -1:
            decision.update(promoted=best, solved=row['score'] >= 95.)
    save(folder/'decision.json', decision)
    print(json.dumps(decision), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    main(parser.parse_args().folder.resolve())

"""Require held-out supervised reach before sending the caption basis through the stock GAN."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import fmean

from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS, HERE, PRODUCT, read, run_fits, save

A,B,BASE='token-basis-gate','token-basis-mean','baseline'
ORACLES={A:('token-basis-oracle',512),B:('token-basis-mean-oracle',512)}
TRAIN={k:(k,448) for k in (A,B,BASE)}
DEV=(22003,22109)
FRESH=(26107,26209,26317,26423,26539)


def phase(path, arms, seeds):
    run_fits(path,list(arms),seeds,arms,located=True)
    data={a:{(s,e):read(path/e/a/f'{s}.json') for e in EFFECTS for s in seeds} for a in arms}
    for key in data[A]:
        for rows in data.values():
            assert rows[key]['data_sha256']==data[A][key]['data_sha256'] and rows[key]['train_norm']==data[A][key]['train_norm']
            if arms is ORACLES:
                assert rows[key]['diagnostic_lr']==.00075 and rows[key]['training_method']=='supervised-diagnostic'
    result={}
    for name,rows in data.items():
        vals={e:fmean(rows[s,e]['score'] for s in seeds) for e in EFFECTS}
        result[name]=dict(score=fmean(vals.values()),effects=vals,seed_means={s:fmean(rows[s,e]['score'] for e in EFFECTS) for s in seeds},
                          quadrant={s:dict(score=rows[s,'quadrant']['score'],inside=rows[s,'quadrant']['diagnostics']['selected']['output_energy_in_region'])
                                    for s in seeds})
    return result


def main(folder,shams,native):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit=read(shams)
    for n in ('toy.py','located_score.py','located_shams.py'):
        if digest(HERE/n)!=audit['source'][n]:raise ValueError('Frozen score source changed')
    verified=read(native)
    assert len(verified['rows'])==3 and all(r['means']['dual-precast']==100 for r in verified['rows'])
    assert not set(FRESH)&(set(DEV)|set(audit['seeds'])|{r['seed'] for r in verified['rows']})
    files=[HERE/n for n in ('token_basis_screen.py','effect_trials.py','located_score.py','located_archive.py','toy.py','reachability_screen.py')]
    files.extend(PRODUCT/n for n in ('lumen_studio/comparison.py','lumen_studio/particles.py','lumen_studio/backends/anima.py','lumen_studio_scoped/training.py'))
    spec=dict(primary=PROTOCOL,dev=DEV,fresh=FRESH,effects=EFFECTS,diagnostic=ORACLES,arms=TRAIN,sham_audit=digest(shams),native_precision=digest(native),
              diagnostic_rule='on both seeds: quadrant >=65 and in-region energy >=.75 and >=25 points above mean-caption null',
              dev_rule='three-effect mean >=80; quadrant >=70; seed means >=15 above both controls on both seeds',
              solution='five fresh seed mean >=95; wins at least 4/5 vs each control',
              source={str(p.relative_to(PRODUCT)):digest(p) for p in files})
    p=folder/'protocol.json'
    if p.exists() and read(p)!=json.loads(json.dumps(spec)):raise ValueError('Sealed study differs')
    save(p,spec)
    if (folder/'decision.json').is_file():return
    diag=phase(folder/'diagnostic',ORACLES,DEV)
    eligible=all(diag[A]['quadrant'][s]['score']>=65 and diag[A]['quadrant'][s]['inside']>=.75
                 and diag[A]['quadrant'][s]['score']-diag[B]['quadrant'][s]['score']>=25 for s in DEV)
    decision=dict(diagnostic=diag,diagnostic_eligible=eligible,solved=False,promoted=None)
    save(folder/'diagnostic.json',decision)
    if eligible:
        dev=phase(folder/'adversarial',TRAIN,DEV)
        advance=dev[A]['score']>=80 and dev[A]['effects']['quadrant']>=70 and all(dev[A]['seed_means'][s]-dev[c]['seed_means'][s]>=15 for s in DEV for c in (B,BASE))
        decision.update(screen=dev,eligible=advance)
        save(folder/'screen.json',decision)
        if advance:
            fresh=phase(folder/'confirmation',TRAIN,FRESH)
            wins={c:sum(fresh[A]['seed_means'][s]>fresh[c]['seed_means'][s] for s in FRESH) for c in (B,BASE)}
            solved=fresh[A]['score']>=95 and min(wins.values())>=4
            decision.update(confirmation=fresh,wins=wins,solved=solved,promoted=A if solved else None)
    save(folder/'decision.json',decision)
    print(json.dumps(decision),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('folder','shams','native'):p.add_argument(key,type=Path)
    a=p.parse_args()
    main(a.folder.resolve(),a.shams.resolve(),a.native.resolve())

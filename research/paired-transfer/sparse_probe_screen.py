"""Gate adversarial caption probes on their matched independent field-regression diagnostic."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import fmean
from safetensors import safe_open
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS,HERE,PRODUCT,read,run_fits,save

A,D,S='sparse-probe','dense-probe','shuffle-probe'
DEV=(36107,36217,36341)
FRESH=(39107,39217,39323,39439,39551)
STOCK={key:(key,448) for key in (A,D,S)}
DIAGNOSTIC={key:(key+'-oracle',512) for key in STOCK}


def phase(folder,arms,seeds,effects):
    run_fits(folder,list(arms),seeds,arms,located=True,effects=effects)
    records={arm:{(s,e):read(folder/e/arm/f'{s}.json') for s in seeds for e in effects} for arm in arms}
    scores={}
    for arm,rows in records.items():
        for (s,e),r in rows.items():
            ref=records[A][s,e]
            assert (r['train_norm'],r['data_sha256'])==(ref['train_norm'],ref['data_sha256'])
            archive=folder/e/arm/f'{s}.weights'
            with safe_open(archive/'raw.safetensors',framework='pt',device='cpu') as handle:
                assert handle.get_tensor('field_blend.temperature').item()==8.
            if arms is DIAGNOSTIC:
                assert r['diagnostic_lr']==.01 and read(archive/'diagnostic.json')['lr']==.01
        scores[arm]=dict(score=fmean(r['score'] for r in rows.values()),effects={e:fmean(rows[s,e]['score'] for s in seeds) for e in effects},
                         seed_means={s:fmean(rows[s,e]['score'] for e in effects) for s in seeds},
                         quadrant_inside=fmean(rows[s,'quadrant']['diagnostics']['selected']['output_energy_in_region'] for s in seeds))
    return scores


def main(folder,shams):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit=read(shams)
    for name in ('toy.py','located_score.py','located_shams.py'):
        if digest(HERE/name)!=audit['source'][name]:raise ValueError('Frozen metric source differs')
    assert not set(FRESH)&(set(DEV)|set(audit['seeds']))
    files=[HERE/n for n in ('sparse_probe_screen.py','effect_trials.py','reachability_screen.py','located_score.py','toy.py','located_archive.py')]
    files.extend(PRODUCT/n for n in ('lumen_studio/sparse_probes.py','lumen_studio/particles.py','lumen_studio_scoped/training.py','lumen_studio/comparison.py','lumen_studio/backends/anima.py'))
    spec=dict(primary=PROTOCOL,dev=DEV,fresh=FRESH,effects=EFFECTS,arms=STOCK,diagnostic=DIAGNOSTIC,
              phase_effects={'diagnostic':['quadrant'],'screen':EFFECTS,'confirmation':EFFECTS},
              rules='512 supervised steps, quadrant mean >=75, inside >=.80, advantage >=30 over BOTH controls. Fresh-start stock three-effect dev mean >=85, quadrant >=75, >=15 above both in each seed mean. Confirmation >=95 and >=4/5 seed wins over both.',
              source={str(p.relative_to(PRODUCT)):digest(p) for p in files},shams=digest(shams))
    p=folder/'protocol.json'
    if p.is_file() and read(p)!=json.loads(json.dumps(spec)):raise ValueError('Sealed probe study differs')
    save(p,spec)
    if (folder/'decision.json').is_file():return
    diag=phase(folder/'diagnostic',DIAGNOSTIC,DEV,('quadrant',))
    eligible=diag[A]['score']>=75 and diag[A]['quadrant_inside']>=.80 and all(diag[A]['score']-diag[c]['score']>=30 for c in (D,S))
    result=dict(diagnostic=diag,diagnostic_eligible=eligible,solved=False,promoted=None)
    save(folder/'diagnostic.json',result)
    if eligible:
        dev=phase(folder/'adversarial',STOCK,DEV,EFFECTS)
        advance=dev[A]['score']>=85 and dev[A]['effects']['quadrant']>=75 and all(dev[A]['seed_means'][s]-dev[c]['seed_means'][s]>=15 for c in (D,S) for s in DEV)
        result.update(screen=dev,eligible=advance)
        save(folder/'screen.json',result)
        if advance:
            fresh=phase(folder/'confirmation',STOCK,FRESH,EFFECTS)
            wins={c:sum(fresh[A]['seed_means'][s]>fresh[c]['seed_means'][s] for s in FRESH) for c in (D,S)}
            solved=fresh[A]['score']>=95 and min(wins.values())>=4
            result.update(confirmation=fresh,wins=wins,solved=solved,promoted=A if solved else None)
    save(folder/'decision.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('shams',type=Path)
    a=p.parse_args()
    main(a.folder.resolve(),a.shams.resolve())

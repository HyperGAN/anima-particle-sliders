"""Measure complete baseline optimizer steps and test generator-only LR on the fixed toy."""
import argparse
import fcntl
import json
import math
from pathlib import Path
from statistics import fmean
from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import EFFECTS,HERE,PRODUCT,read,run_fits,save

BASE,FAST='step-control','step-g4'
ARMS={a:(a,448) for a in (BASE,FAST)}
DEV=(22003,)
REPLICATION=(40127,40241,40351)
FRESH=(41113,41227,41341,41453,41563)


def check_rates(left,right):
    if len(left)!=len(right) or not left:
        raise ValueError('Missing observations of optimizer updates')
    for c,g in zip(left,right,strict=True):
        assert c['tick']==g['tick'] and c['target_rms']==g['target_rms']
        owners=set()
        for x,y in zip(c['rates'],g['rates'],strict=True):
            owner=x['owner'];owners.add(owner)
            assert x['names']==y['names'] and owner==y['owner']
            ratio=4 if owner=='network' else 1
            assert math.isclose(y['lr'],ratio*x['lr'],rel_tol=1e-8,abs_tol=1e-10)
        if owners!={'network','prior','critic'}:
            raise ValueError('Could not verify separate network, bank and critic optimizer rates')


def phase(folder,seeds,effects):
    run_fits(folder,list(ARMS),seeds,ARMS,located=True,effects=effects)
    records={a:{} for a in ARMS}
    for seed in seeds:
        for effect in effects:
            c,g=(read(folder/effect/a/f'{seed}.json') for a in (BASE,FAST))
            assert c['data_sha256']==g['data_sha256'] and c['train_norm']==g['train_norm']
            check_rates(c['field_steps'],g['field_steps'])
            for arm,r in ((BASE,c),(FAST,g)):
                probe=r['field_steps']
                assert len(probe)==20 and probe[-1]['tick']==448
                records[arm][seed,effect]=dict(score=r['score'],unit_gain=r['diagnostics']['unit']['median_projected_gain'],
                    unit_cosine=r['diagnostics']['unit']['mean_cosine'],mean_step_cosine=fmean(v['step_cosine'] for v in probe),
                    mean_step_rms=fmean(v['step_rms'] for v in probe),mean_projected_step=fmean(v['mean_projected_step'] for v in probe))
    return {a:dict(score=fmean(v['score'] for v in data.values()),
                   effects={e:fmean(data[s,e]['score'] for s in seeds) for e in effects},
                   seeds={str(s):{e:data[s,e] for e in effects} for s in seeds}) for a,data in records.items()}


def main(folder,shams):
    folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit=read(shams)
    for n in ('toy.py','located_score.py','located_shams.py'):
        if digest(HERE/n)!=audit['source'][n]:raise ValueError('Audited metric source differs')
    assert not set(FRESH)&(set(DEV)|set(REPLICATION)|set(audit['seeds']))
    files=[HERE/n for n in ('optimizer_step_screen.py','optimizer_probe.py','effect_trials.py','located_score.py','located_archive.py','toy.py','reachability_screen.py')]
    files.extend(PRODUCT/n for n in ('lumen_studio_scoped/training.py','lumen_studio/particles.py','lumen_studio/comparison.py'))
    protocol=dict(primary=PROTOCOL,arms=ARMS,dev=DEV,replication=REPLICATION,fresh=FRESH,effects=EFFECTS,
                  phase_effects={'screen':['constant'],'replication':['constant'],'confirmation':EFFECTS},sham_audit=digest(shams),
                  screen='One dev seed: 4x network LR unit gain >=.40, constant score delta >=15, mean complete-step cosine >.10',
                  replication_rule='Three separate constant-only fixtures, score delta >=15 and unit cosine >=.70 on each',
                  solution='Stock three-effect mean >=95 across five further fresh seeds and >=4 seed wins against control',
                  source={str(p.relative_to(PRODUCT)):digest(p) for p in files})
    p=folder/'protocol.json'
    if p.is_file() and read(p)!=json.loads(json.dumps(protocol)):raise ValueError('Sealed step study differs')
    save(p,protocol)
    if (folder/'decision.json').is_file():return
    dev=phase(folder,DEV,('constant',))
    k=str(DEV[0]);a=dev[FAST]['seeds'][k]['constant'];b=dev[BASE]['seeds'][k]['constant']
    go=a['score']-b['score']>=15 and a['unit_gain']>=.40 and a['mean_step_cosine']>.10
    result=dict(screen=dev,eligible=go,solved=False,promoted=None)
    save(folder/'screen.json',result)
    if go:
        rep=phase(folder/'replication',REPLICATION,('constant',))
        advance=all(rep[FAST]['seeds'][str(s)]['constant']['unit_cosine']>=.70 and
                    rep[FAST]['seeds'][str(s)]['constant']['score']-rep[BASE]['seeds'][str(s)]['constant']['score']>=15 for s in REPLICATION)
        result.update(replication=rep,replicated=advance)
        save(folder/'replication.json',result)
        if advance:
            confirm=phase(folder/'confirmation',FRESH,EFFECTS)
            wins=sum(fmean(v['score'] for v in confirm[FAST]['seeds'][str(s)].values())>
                     fmean(v['score'] for v in confirm[BASE]['seeds'][str(s)].values()) for s in FRESH)
            solved=confirm[FAST]['score']>=95 and wins>=4
            result.update(confirmation=confirm,wins=wins,solved=solved,promoted=FAST if solved else None)
    save(folder/'decision.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('shams',type=Path)
    a=p.parse_args()
    main(a.folder.resolve(),a.shams.resolve())

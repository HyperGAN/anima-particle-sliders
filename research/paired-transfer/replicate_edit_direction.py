"""Repeat the sealed native edit-coordinate field-teaching comparison on matched backbones."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from statistics import fmean

from edit_coordinate_direction import ARMS, STATES
from located_screen import digest
from toy import atomic_json


def run(folder,previous):
    get=lambda p:json.loads(p.read_text())
    seeds=(44203,44317)
    impl=Path(__file__).resolve().with_name('edit_coordinate_direction.py')
    assert get(previous/'decision.json')['eligible']
    folder.mkdir(parents=True,exist_ok=True)
    spec=dict(dev=seeds,first_seed=44101,previous=digest(previous/'decision.json'),same_rules=get(previous/'protocol.json')['rule'],
              scope='Repeat the 12-cell teaching diagnostic on two additional backbones already used for the W128 direction study. Report every arm for each seed.',
              source={p.name:digest(p) for p in (Path(__file__),impl)})
    protocol=folder/'protocol.json'
    if protocol.exists() and get(protocol)!=json.loads(json.dumps(spec)):raise ValueError('Replication protocol differs')
    atomic_json(protocol,spec)
    def one(seed):
        sub=folder/str(seed);sub.mkdir(exist_ok=True)
        with (sub/'run.log').open('a') as log:
            subprocess.run([sys.executable,'-u',str(impl),str(sub),'--seed',str(seed)],stdout=log,stderr=log,check=True)
        for state in STATES:
            for arm in ARMS:
                row=sub/state/arm/'result.json'; d=get(row)
                assert d['seed']==seed and d['state']==state and d['arm']==arm and digest(row.parent/'critic.safetensors')==d['weights_sha256']
        return get(sub/'decision.json')
    with ThreadPoolExecutor(max_workers=2) as pool:
        cases={str(seed):r for seed,r in zip(seeds,pool.map(one,seeds),strict=True)}
    all_seeds={'44101':get(previous/'decision.json'),**cases}
    mean={s:{a:{k:fmean(r['diagnostic'][s][a][k] for r in all_seeds.values()) for k in ('residual_cosine','in_target_region')} for a in ARMS} for s in STATES}
    atomic_json(folder/'decision.json',dict(cases=all_seeds,mean=mean,replicated=all(v['eligible'] for v in cases.values()),solved=False,promoted=None))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('previous',type=Path)
    a=p.parse_args();run(a.folder.resolve(),a.previous.resolve())

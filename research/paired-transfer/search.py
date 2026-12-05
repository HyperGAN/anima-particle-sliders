"""Run matched hill-climb rounds across local GPUs. Completed per-seed results are reusable."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
from queue import Queue
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEARCH = (1103, 1229, 1447)
CONFIRM = (2029, 2111, 2221, 2339, 2477)
BASE = (.15, 128, "absolute")
FIRST = [BASE, (.075,128,"absolute"), (.30,128,"absolute"), (.15,64,"absolute"),
         (.15,256,"absolute"), (.15,128,"edit"), (.0375,128,"absolute")]


def name(recipe):
    sigma,width,coordinates = recipe
    return f"{coordinates}-s{sigma:g}-w{width}"


def neighbors(recipe):
    sigma,width,coordinates = recipe
    return [(round(sigma*k,6),width,coordinates) for k in (.75,1.4)] + [
        (sigma,w,coordinates) for w in (max(32,width//2),min(512,width*2))] + [
        (sigma,width,"edit" if coordinates=="absolute" else "absolute"),
        (round(sigma*.75,6),width,"edit" if coordinates=="absolute" else "absolute")]


def run_search(args):
    dest = args.output.resolve()
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    overall_lock=(dest/'search.lock').open('a')
    fcntl.flock(overall_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    files=[HERE/'toy.py', HERE/'search.py', ROOT/'lumen_studio/comparison.py',
           ROOT/'lumen_studio_scoped/training.py']
    protocol={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    protocol_hash=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()

    def write(p, data):
        tmp=p.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,indent=2)+'\n')
        tmp.replace(p)

    policy=dict(baseline=name(BASE),metric="100 × mean over scenes of dose agreement at half and full strength (1:2), with a 10% collateral-drift discount",
                search_seeds=SEARCH,confirmation_seeds=CONFIRM,steps=448,horizon=1024,source=protocol)
    manifest=dest/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text())!=json.loads(json.dumps(policy)):
        raise ValueError("Existing search uses different code or protocol")
    write(manifest,policy)
    slots=Queue()
    for _ in range(args.per_gpu):
        for gpu in args.gpus:
            slots.put(gpu)
    def fit(recipe, seed):
        p=dest/name(recipe)/f'{seed}.json'
        p.parent.mkdir(exist_ok=True)
        expected=dict(sigma=recipe[0],width=recipe[1],coordinates=recipe[2])
        if not p.exists():
            gpu=slots.get()
            try:
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                         OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
                cmd=[sys.executable,str(HERE/'toy.py'),'--seed',str(seed),'--sigma',str(recipe[0]),
                     '--width',str(recipe[1]),'--coordinates',recipe[2],'--output',str(p)]
                with p.with_suffix('.log').open('a') as log:
                    print('start',gpu,name(recipe),seed,flush=True)
                    subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            finally:
                slots.put(gpu)
        d=json.loads(p.read_text())
        if not (d['protocol']=='paired-effect-transfer-v2' and d['seed']==seed and d['recipe']==expected and d['steps']==448 and
                d['source']==protocol['research/paired-transfer/toy.py'] and d['pg_version']=='0.16.2'):
            raise ValueError(f"Unmatched receipt {p}")
        return d['score']

    def evaluate(recipes, seeds):
        unique=list(dict.fromkeys(recipes)); scores={r:{} for r in unique};errors=[]
        with ThreadPoolExecutor(max_workers=slots.qsize()) as pool:
            futures={pool.submit(fit,r,seed):(r,seed) for seed in seeds for r in unique}
            for f in as_completed(futures):
                r,seed=futures[f]
                try:
                    scores[r][seed]=f.result()
                except Exception as error:
                    errors.append((name(r),seed,str(error)))
                    print('error',errors[-1],flush=True)
        if errors: raise RuntimeError(errors)
        return scores

    def summarize(scores):
        return sorted([dict(name=name(r),recipe=r,score=statistics.mean(s.values()),seeds=s)
                       for r,s in scores.items()],key=lambda x:(-x['score'],x['name']))

    first=summarize(evaluate(FIRST,SEARCH))
    write(dest/'round1.json',first)
    print('round1',first[0],flush=True)
    second=list(dict.fromkeys([*FIRST,*neighbors(first[0]['recipe'])]))
    ranking=summarize(evaluate(second,SEARCH))
    write(dest/'round2.json',ranking)
    finalist=tuple(next(row['recipe'] for row in ranking if tuple(row['recipe'])!=BASE))
    final=summarize(evaluate([BASE,finalist],CONFIRM))
    values={tuple(r['recipe']):r['seeds'] for r in final}
    gains=[values[finalist][s]-values[BASE][s] for s in CONFIRM]
    confirmed=statistics.mean(gains)>0 and sum(g>0 for g in gains)>=4
    decision=dict(source=protocol_hash,baseline=BASE,challenger=finalist,ranking=final,
                  paired_gains=gains,confirmed=confirmed)
    write(dest/'decision.json',decision)
    print(json.dumps(decision),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpus',type=int,nargs='+',default=[0,1])
    p.add_argument('--per-gpu',type=int,required=True)
    run_search(p.parse_args())

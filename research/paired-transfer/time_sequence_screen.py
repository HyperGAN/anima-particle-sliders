"""Final matched screen for diffusion-time conditioning and sequence-aware routing."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,subprocess,sys
from pathlib import Path
from statistics import fmean
from neon_search import save

HERE=Path(__file__).resolve().parent
PRODUCT=HERE.parents[1]
ARMS=('baseline','time','sequence','time-shuffle')
SEEDS=(6101,6203)
FRESH=(8101,8221,8339,8461,8573)
EFFECTS=('constant','context','quadrant')

def main(root):
    root.mkdir(parents=True,exist_ok=True)
    source=[Path(__file__),HERE/'effect_trials.py',HERE/'toy.py',PRODUCT/'lumen_studio/comparison.py',
            PRODUCT/'lumen_studio/particles.py',PRODUCT/'lumen_studio_scoped/training.py']
    protocol=dict(arms=ARMS,screen_seeds=SEEDS,confirmation_seeds=FRESH,
                  screen_rule='time or sequence must beat baseline by 3 and shuffled-time control by 1.5 on each seed',
                  confirmation_rule='mean gain >=2.5, 4/5 positive seed means, constant and context mean gain each >= -1',
                  calibration_max=10,effects=EFFECTS,source={str(p.relative_to(PRODUCT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source})
    p=root/'protocol.json'
    if p.is_file() and json.loads(p.read_text())!=json.loads(json.dumps(protocol)): raise ValueError('Protocol changed')
    save(p,protocol)
    def run(arms,seeds,effects):
        matrix=[(e,s,a) for e in effects for s in seeds for a in arms]
        def slot(i):
            gpu=(i%2+i//4)%2
            for effect,seed,arm in matrix[i::8]:
                out=root/effect/arm/f'{seed}.json';out.parent.mkdir(parents=True,exist_ok=True)
                if not out.exists():
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(PRODUCT)+':/tmp/pgan-libs162-fixed',
                             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                    with out.with_suffix('.log').open('a') as log:
                        subprocess.run([sys.executable,str(HERE/'effect_trials.py'),'--effect',effect,'--seed',str(seed),
                                        '--recipe',arm,'--extended','--output',str(out)],env=env,cwd=PRODUCT,stdout=log,stderr=log,check=True)
                trial=json.loads(out.read_text())
                assert (trial['protocol'],trial['recipe'],trial['effect'],trial['seed'],trial['steps'])==('quadrant-scale-ablation-v1',arm,effect,seed,448)
        with ThreadPoolExecutor(8) as pool:list(pool.map(slot,range(8)))
    def read(e,s,a):return json.loads((root/e/a/f'{s}.json').read_text())
    def summarize(arms,seeds,effects):
        result={}
        for a in arms:
            by_seed={};by_effect={}; scores=[];unit=[]; strengths=[]
            for e in effects:
                by_effect[e]=[]
                for s in seeds:
                    d,b=read(e,s,a),read(e,s,'baseline')
                    assert (d['data_sha256'],d['train_norm'])==(b['data_sha256'],b['train_norm'])
                    gain=d['score']-b['score']
                    by_effect[e].append(gain);by_seed.setdefault(s,[]).append(gain)
                    scores.append(d['score']);unit.append(d['unit']['score']);strengths.append(d['selected']['strength'])
            result[a]=dict(score=fmean(scores),unit=fmean(unit),gains=strengths,
                           seed_gain={k:fmean(v) for k,v in by_seed.items()},effect_gain={k:fmean(v) for k,v in by_effect.items()})
        return result
    run(ARMS,SEEDS,('quadrant',))
    screen=summarize(ARMS,SEEDS,('quadrant',))
    eligible=[a for a in ('time','sequence') if all(screen[a]['seed_gain'][s]>=3 and
                       screen[a]['seed_gain'][s]-screen['time-shuffle']['seed_gain'][s]>=1.5 for s in SEEDS)]
    d=dict(screen=screen,eligible=eligible,promoted=None)
    if eligible:
        finalist=max(eligible,key=lambda a:screen[a]['score'])
        run(('baseline',finalist),FRESH,EFFECTS)
        confirmation=summarize(('baseline',finalist),FRESH,EFFECTS)
        d['confirmation']=confirmation
        row=confirmation[finalist];gains=row['seed_gain'].values()
        if fmean(gains)>=2.5 and sum(g>0 for g in gains)>=4 and min(row['effect_gain'][e] for e in ('constant','context'))>=-1:
            d['promoted']=finalist
    save(root/'decision.json',d)
    print(json.dumps(d),flush=True)

if __name__=='__main__':main(Path(sys.argv[1]).resolve())

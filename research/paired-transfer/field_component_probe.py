"""Cross the learned caption edit and mask with their teacher components, evaluation only."""
from pathlib import Path
import argparse, json, hashlib
import torch
from effect_trials import Scenes,train_scale
from located_score import pair_score,references
from toy import runtime,trajectory,GAINS,VARIATION,atomic_json
from lumen_studio.particles import ParticleAdapter
def main(f,dest,device):
    row=json.loads(f.read_text())
    assert row['effect']=='quadrant' and row['recipe'] in ('dual-oracle','dual-spatial','pos-sep-oracle','pos-sep-mean-oracle')
    weights=f.with_suffix('.weights')/'raw.safetensors'
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==row['archive'][weights.name]
    rt=runtime(row['seed'],device);rt.identity=dict(rt.identity,protocol='multi-effect-v1')
    net=ParticleAdapter.for_export(rt.transformer,weights);net.load_export(weights,model_identity=rt.identity);net.to(rt.device)
    seed=row['seed']
    train,cal,test=[Scenes.make(seed+off,n,rt.device,'quadrant') for off,n in ((10000,64),(20000,64),(30000,128))]
    scale,*_=train_scale(rt,train,'quadrant')
    @torch.no_grad()
    def panel_scores(data, matrix):
        panel=data.panel(rt,scale);ref=references(rt,data,scale,panel)
        caption=data.tokens.to(rt.dtype)
        edit,mask=net.field_blend(caption,net.branches[0],net.particles)
        out={}
        for name,gains in matrix.items():
            teacher_edit='teacher-edit' in name
            teacher_mask='teacher-mask' in name
            cache={}
            def pred(dose):
                if dose not in cache:
                    if teacher_edit:
                        text=data.tokens + dose*data.gate[:,None,None]*data.shift
                    else:
                        text=(caption.float()+dose*edit).to(rt.dtype)
                    blend=scale*data.mask if teacher_mask else mask
                    def field(x,t,_):
                        base=rt.predict(x,t,caption)
                        edited=rt.predict(x,t,text)
                        return (base+blend*(edited-base)).to(rt.dtype)
                    cache[dose]=trajectory(rt,data.x,data.tokens,predict=field)[1]
                return cache[dose]
            out[name]=[dict(dial=g,score=pair_score(panel,ref,data.mask,pred(g/2),pred(g))['score']) for g in gains]
        return out

    cases=('learned-edit+learned-mask','teacher-edit+learned-mask','learned-edit+teacher-mask','teacher-edit+teacher-mask')
    curve=panel_scores(cal,{n:(*GAINS,6.,7.,8.,9.,10.) for n in cases})
    dials={n:[max(vals,key=lambda r:(r['score'],-r['dial']))['dial']] for n,vals in curve.items()}
    results={split:panel_scores(data,dials) for split,data in [('training',train),('heldout',test)]}
    assert abs(results['heldout']['teacher-edit+teacher-mask'][0]['score']-100)<1e-7
    out=dict(scope='evaluation-only oracle substitutions on the same trained adapter replayed on a common device; separate calibration dial for each case; no candidate credit',
             device=device,trained_by=row['training_method'],native_gpu_score=row['score'],weights_sha256=row['archive'][weights.name],seed=seed,dials=dials,results=results)
    atomic_json(dest,out)
    print(json.dumps(out),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fit',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    main(args.fit,args.output,args.device)

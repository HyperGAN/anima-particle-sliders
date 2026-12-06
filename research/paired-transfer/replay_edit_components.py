"""Evaluation-only substitutions into the fitted shared caption, spatial and magnitude factors."""
from pathlib import Path
import argparse
import hashlib,json
import numpy as np
import torch
from safetensors.torch import load_file
from edit_identification import SharedEdit,mask_for
from effect_trials import Scenes,train_scale
from located_score import references,pair_score
from toy import runtime,trajectory,GAINS,atomic_json
cases=('intact','correct-location','correct-scene-magnitude','correct-edit-direction','correct-field-scale','exact')
def decode(tree):
    if 'leaf' in tree:return np.array(tree['leaf'])
    return (tree['feature'],tree['threshold'],decode(tree['left']),decode(tree['right']))
@torch.no_grad()
def run(source,effect):
    folder=source/effect/'paired-fields'
    trained=json.loads((folder/'result.json').read_text())
    assert all(hashlib.sha256((folder/f).read_bytes()).hexdigest()==trained[k] for f,k in [('weights.safetensors','weights_sha256'),('tree.json','tree_sha256')])
    seed=trained['seed'];rt=runtime(seed,'cpu')
    model=SharedEdit();model.load_state_dict(load_file(str(folder/'weights.safetensors')))
    tree=decode(json.loads((folder/'tree.json').read_text()))
    train,cal,test=(Scenes.make(seed+off,n,rt.device,effect) for off,n in ((10000,64),(20000,64),(30000,128)))
    scale,*_=train_scale(rt,train,effect)
    train_g=model.gate(train.tokens.flatten(1)).mean().exp().item()
    truth_mean=train.gate.log().mean().exp().item()
    def panel(data,opts):
        target=data.panel(rt,scale);ref=references(rt,data,scale,target)
        learned_gain=model.gate(data.tokens.flatten(1)).exp().view(-1,1,1)
        actual_gain=data.gate.view(-1,1,1)
        predicted_mask=mask_for(tree,data.tokens)
        rows={}
        for name,gains in opts.items():
            direction=model.delta
            if name=='correct-edit-direction':
                direction=data.shift*model.delta.double().norm().item()/data.shift.double().flatten(1).norm(dim=1).reshape(-1,1,1).to(data.shift)
            amp=scale if name in ('correct-field-scale','exact') else model.log_amplitude.exp().item()
            mask=data.mask if name in ('correct-location','exact') else predicted_mask
            gate=actual_gain*train_g/truth_mean if name=='correct-scene-magnitude' else learned_gain
            if name=='exact':
                direction=data.shift;gate=actual_gain
            cache={}
            def at(dose):
                if dose not in cache:
                    text=data.tokens.float()+dose*gate*direction
                    def field(x,t,c):
                        off=rt.predict(x,t,c);full=rt.predict(x,t,text)
                        return (off+amp*mask*(full-off)).to(rt.dtype).float()
                    cache[dose]=trajectory(rt,data.x,data.tokens,predict=field)[1]
                return cache[dose]
            rows[name]=[dict(dial=g,score=pair_score(target,ref,data.mask,at(g/2),at(g))['score']) for g in gains]
        return rows
    options=panel(cal,{k:(*GAINS,6.,7.,8.,9.,10.) for k in cases})
    selected={k:[max(v,key=lambda d:(d['score'],-d['dial']))['dial']] for k,v in options.items()}
    result=panel(test,selected)
    assert abs(result['intact'][0]['score']-trained['selected']['score'])<1e-7
    assert abs(result['exact'][0]['score']-100)<1e-7
    truth=test.shift[0].flatten().double();estimated=model.delta.flatten().double()
    gain=model.gate(test.tokens.flatten(1)).flatten().exp().double()
    magnitude=test.gate.double()
    corr=torch.corrcoef(torch.stack([gain,magnitude]))[0,1].item() if magnitude.std()>0 and gain.std()>0 else None
    stats=dict(displacement_cosine=torch.nn.functional.cosine_similarity(truth,estimated,dim=0).item(),
               displacement_norm_ratio=(estimated.norm()/truth.norm()).item(),learned_field_amplitude=model.log_amplitude.exp().item(),
               reference_field_amplitude=scale,heldout_gate_correlation=corr,heldout_predicted_gate_sd=gain.std().item(),
               heldout_teacher_gate_sd=magnitude.std().item())
    rt.mixer.close()
    return dict(seed=seed,effect=effect,training='supervised diagnostic only',heldout=result,component_summary=stats,weights=trained['weights_sha256'])
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('diagnostic',type=Path,help='Parent of the fitted constant, context and quadrant directories')
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    res=[run(args.diagnostic,e) for e in ('constant','context','quadrant')]
    atomic_json(args.output,dict(scope='held-out diagnostic-only substitutions with calibration-only dial per case; direction swap retains learned edit norm; magnitude swap uses training geometric means to match scale; no retraining',rows=res))

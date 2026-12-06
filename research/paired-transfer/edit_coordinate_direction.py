"""Matched test of whether neutral-centering localizes the native adversarial field gradient."""
import argparse
import hashlib
import json
from pathlib import Path

from safetensors.torch import save_file

from dose_shape import native
from effect_trials import Scenes, train_scale
from lumen_studio.edit_coordinate_critic import EditCoordinateCritic, MODES
from teaching_direction import SIGMA, SceneIntercept, evaluate, fit
from toy import atomic_json, runtime

SEED = 44101
ARMS = (*MODES, 'centered')
STATES = {'wrong-site':'wrong-site', 'under':'0.5', 'over':'1.5'}


def main(folder,seed=SEED):
    folder.mkdir(exist_ok=True, parents=True)
    code = Path(__file__).resolve().parent
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    files = (Path(__file__),code/'dose_shape.py',code/'teaching_direction.py',code.parents[1]/'lumen_studio/edit_coordinate_critic.py')
    passed_controls = 'Minimum .40 wrong-site cosine and .50 intended-site energy, both above W128 and absolute. Under/over residual cosine >=.35. Shuffled wrong-site cosine <=.05 and energy within .10 of .25.'
    proto=dict(seed=seed,arms=ARMS,states=STATES,steps=64,g_steps=0,sigma=SIGMA,training=64,heldout=128,common_draws=16,
               scaling='All quadratic arms use the same RMS from all 64 training-scene field edits at t650, floored in quadrature by common noise. Reference and neutral in the condition are clean.',
               rule=passed_controls,source={p.name:sha(p) for p in files})
    path = folder/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(proto)):
        raise ValueError('Edit-coordinate diagnostic protocol differs')
    atomic_json(path,proto)
    if (folder/'decision.json').exists():return
    rt=runtime(seed,'cpu');train=Scenes.make(seed+10000,64,rt.device,'quadrant');held=Scenes.make(seed+30000,128,rt.device,'quadrant')
    scale,*_=train_scale(rt,train,'quadrant')
    neutral,ref,fields=native(rt,train,scale,True);eo,er,eval_fields=native(rt,held,scale,True);rt.mixer.close()
    rms=(ref-neutral).double().square().mean().sqrt().item()
    def factory(arm):
        if arm=='centered':return SceneIntercept(arm)
        return EditCoordinateCritic(neutral.shape[1],1.,mode=arm,edit_rms=rms,sigma=SIGMA)
    results={}
    for state,key in STATES.items():
        group=results[state]={}
        for arm in ARMS:
            dest=folder/state/arm;dest.mkdir(exist_ok=True,parents=True)
            result=dest/'result.json'; weights=dest/'critic.safetensors'
            if result.exists():
                row=json.loads(result.read_text())
                assert row['arm']==arm and row['state']==state and sha(weights)==row['weights_sha256']
            else:
                critic,trace=fit(arm,seed,neutral,ref,fields[key],factory=factory)
                reading=evaluate(critic,seed,eo,er,eval_fields[key],held.mask)
                save_file({k:v.detach().cpu().contiguous() for k,v in critic.state_dict().items()},str(weights))
                row=dict(arm=arm,state=state,seed=seed,train_edit_rms=rms,reading=reading,trace=trace,weights_sha256=sha(weights))
                atomic_json(result,row);print(state,arm,reading,flush=True)
            group[arm]=row['reading']
    a,ab,null=MODES
    wrong=results['wrong-site'];v=wrong[a]
    passed=(v['residual_cosine']>=.40 and v['in_target_region']>=.50 and
            all(v[m]>wrong[b][m] for m in ('residual_cosine','in_target_region') for b in (ab,'centered')) and
            all(results[k][a]['residual_cosine']>=.35 for k in ('under','over')) and
            wrong[null]['residual_cosine']<=.05 and abs(wrong[null]['in_target_region']-.25)<=.10)
    atomic_json(folder/'decision.json',dict(diagnostic=results,eligible=passed,solved=False,promoted=None))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--seed',type=int,default=SEED)
    a=p.parse_args();main(a.folder.resolve(),a.seed)

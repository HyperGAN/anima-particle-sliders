"""Store the raw trained adapter with both blind scores in one atomic publication."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json

import torch
from effect_trials import rms
from toy import VARIATION, atomic_json


@torch.no_grad()
def permutation_response(rt, data, scale, strength):
    from caption_order_probe import quadrant
    caption = data.tokens[:, [0,3,2,1]].contiguous()
    swapped = replace(data, tokens=caption, mask=quadrant(caption,data.x))
    sets = (data,swapped)
    with rt.mixer.scales({}):
        neutral = [rt.predict(d.x,650.,d.tokens) for d in sets]
        targets = [d.predictor(rt,1.,scale)(d.x,650.,None) - n for d,n in zip(sets,neutral)]
    with rt.mixer.scales({VARIATION:strength}):
        edits = [rt.predict(d.x,650.,d.tokens) - n for d,n in zip(sets,neutral)]
    teacher = rms(targets[0]-targets[1])
    return dict(timestep=650.,strength=strength,precision='native-bfloat16',
                fraction_of_teacher_change=rms(edits[0]-edits[1])/teacher,
                teacher_rms=teacher, permuted_token_order=[0,3,2,1])


def recover(dest, recipe, effect, seed, steps, *, generator_rate_factor=None, backbone="toy-random-cosmos-one-block", training_scenes=64, trajectory_schedule="legacy4", fit_seed=None, teacher_mixture="all-full"):
    folder = dest.with_suffix('.weights')
    if not folder.is_dir():
        return False
    result = json.loads((folder/'result.json').read_text())
    if (result['recipe'],result['effect'],result['seed'],result['steps']) != (recipe,effect,seed,steps):
        raise ValueError('Archived run identity differs')
    if result.get("teacher_mixture",{}).get("mode","all-full") != teacher_mixture:
        raise ValueError("Archived training teachers differ from the requested mixture")
    if result.get("generator_rate_factor", 1) != (generator_rate_factor or 1):
        raise ValueError("Archived generator learning rate differs")
    if result.get("fit_seed", seed) != (seed if fit_seed is None else fit_seed):
        raise ValueError("Archived fit seed differs")
    if result.get("trajectory_schedule", "legacy4") != trajectory_schedule:
        raise ValueError("Archived trajectory schedule differs")
    if result.get("training_selection", {}).get("exposed_scenes",64) != training_scenes:
        raise ValueError("Archived teacher count differs")
    if result.get("backbone", "toy-random-cosmos-one-block") != backbone:
        raise ValueError("Archived backbone differs")
    for name, sha in result['archive'].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest() != sha:
            raise ValueError(f'Invalid archived artifact {name}')
    atomic_json(dest,result)
    return True


def publish(owner, dest, result):
    folder = dest.with_suffix('.weights')
    folder.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp)/'weights'
        stage.mkdir()
        raw = stage/'raw.safetensors'
        if result['training_method'] == 'supervised-diagnostic':
            # The independent diagnostic optimizer does not advance the GAN.
            identity = owner.responses.identity()['index']
            sha = owner.adapter.export(raw, model_identity=owner.runtime.identity,
                    normalization=dict(method='supervised-training-field-diagnostic', response_scale=1.),
                    manifest_hash=identity['identity']['manifest_sha256'], step=result['steps'])
            atomic_json(stage/'diagnostic.json',dict(optimizer='AdamW', lr=.001, completed_steps=result['steps'],
                        training_method=result['training_method'], cache_fingerprint=identity['fingerprint']))
        else:
            if owner.step != result['steps']:
                raise ValueError('Unexpected adversarial step')
            sha = owner.export(raw).sha256
        if 'reference_gradient' in result or result['geometry'].get('critic')=='per-site-quadratic':
            from safetensors.torch import save_file
            state = {name:v.detach().cpu().contiguous() for name,v in owner.game.critic.state_dict().items()}
            save_file(state,str(stage/'critic.safetensors'),
                      metadata={'recipe':result['recipe'],'steps':str(result['steps']),'purpose':'held-out gradient replay'})
        result['archive'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(stage.iterdir())}
        if result['archive'][raw.name] != sha:
            raise ValueError('Unexpected RAW identity or training step')
        atomic_json(stage/'result.json',result)
        stage.rename(folder)
    atomic_json(dest,result)

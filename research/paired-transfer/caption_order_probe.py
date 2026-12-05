"""Counterfactual caption reorder probe. This probe never updates an adapter or chooses a trained model."""
import json
from dataclasses import replace
from pathlib import Path
import sys

import torch

from effect_trials import Scenes, rms, train_scale
from toy import VARIATION, atomic_json, runtime
from lumen_studio.particles import ParticleAdapter


def quadrant(tokens, x):
    y = torch.arange(x.shape[-2], device=x.device)[None, :, None] >= x.shape[-2]//2
    col = torch.arange(x.shape[-1], device=x.device)[None, None, :] >= x.shape[-1]//2
    return ((y == (tokens[:,1,4] > 0)[:,None,None]) &
            (col == (tokens[:,1,5] > 0)[:,None,None]))[:,None,None].to(x)


@torch.no_grad()
def one(seed):
    rt = runtime(seed, 'cpu')
    # The positional symmetry is exact in real arithmetic. Probe it in FP32 to reduce rounding noise.
    rt.dtype = torch.float32
    rt.transformer.float()
    train = Scenes.make(seed + 10000, 64, rt.device, 'quadrant')
    held = Scenes.make(seed + 30000, 128, rt.device, 'quadrant')
    assert torch.equal(held.mask, quadrant(held.tokens,held.x))
    scale, _, _ = train_scale(rt, train, 'quadrant')
    caption = held.tokens[:,[0,3,2,1],:].contiguous()
    swapped = replace(held, tokens=caption, mask=quadrant(caption,held.x))
    flips = (swapped.mask != held.mask).flatten(1).any(1)
    assert flips.any()
    time = 650.
    def field(batch):
        return batch.predictor(rt, 1., scale)(batch.x,time,None)
    def predict(batch):
        return rt.predict(batch.x,time,batch.tokens)
    neutral = predict(held); other_neutral = predict(swapped)
    teacher = field(held) - neutral; other_teacher = field(swapped) - other_neutral
    target_rms = rms(teacher)
    target_change = rms(other_teacher-teacher)
    measured = {}
    for idx, variant in enumerate(('baseline','pos-txt-attn','pos-seq','pos-tok-mod','pos-tok-null')):
        torch.manual_seed(seed)
        adapter = ParticleAdapter(rt.transformer,winner=True,generator_variant=variant)
        for branch in adapter.branches:
            branch.up.weight.normal_(std=.12)
            if variant == 'pos-seq':
                # Exercise the position inputs after initialization; fresh columns start at zero.
                branch.routed.router.network[0].weight[:, -4:].normal_(std=.2)
        if adapter.velocity_text is not None:
            adapter.velocity_text.out.weight.normal_(std=.12)
        name = VARIATION+str(idx)
        rt.mixer.add(name,adapter)
        with rt.mixer.scales({name:1.}):
            original_edit = predict(held) - neutral
            permuted_edit = predict(swapped) - other_neutral
        measured[variant] = dict(randomized_edit_rms=rms(original_edit),permutation_rms=rms(original_edit-permuted_edit),
                                 fraction_of_teacher_change=rms(original_edit-permuted_edit)/target_change)
    rt.mixer.close()
    return dict(seed=seed,heldout_count=len(held.x),changed_quadrants=int(flips.sum()),timestep=time,
                neutral_permutation_rms=rms(neutral-other_neutral),teacher_edit_rms=target_rms,
                teacher_permutation_rms=target_change,teacher_change_over_edit=target_change/target_rms,adapters=measured)


if __name__ == '__main__':
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True,exist_ok=True)
    result = dict(precision='FP32 compute on the toy frozen BF16 initialization',token_permutation=[0,3,2,1],
                  scope='counterfactual symmetry probe with nonzero randomized adapters, outside the primary leaderboard',
                  rows=[one(seed) for seed in (10331,10457)])
    atomic_json(out,result)
    print(json.dumps(result),flush=True)

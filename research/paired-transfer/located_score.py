"""Effect transition score v2. Teacher-only quantities are used exclusively in evaluation."""
from dataclasses import replace

import torch

from toy import GROUPS, VARIATION, trajectory

PROTOCOL = 'located-effect-transition-v2'


def scene_values(off, target, on, unmasked_target, mask):
    mask = mask.double()
    desired, diffuse, actual = (field.double() - off.double() for field in (target, unmasked_target, on))
    error = actual - desired
    inside_direction = mask * desired
    outside_direction = (1 - mask) * diffuse

    def energy(x):
        return x.square().flatten(1).sum(1)

    def project(direction):
        # A channel-space projection at each site prevents opposite effects in
        # different locations from cancelling before the spatial energy reduction.
        norm = direction.square().sum(dim=1, keepdim=True)
        gain = (error * direction).sum(dim=1, keepdim=True) / norm.clamp_min(1e-16)
        return gain * direction

    inside_energy = energy(inside_direction)
    if not bool((inside_energy > 1e-8).all()):
        raise ValueError('Unmeasurable intended effect within the requested region')
    inside_error = project(inside_direction)
    outside_error = project(outside_direction)
    inside = (1 - (energy(inside_error) / inside_energy).sqrt()).clamp(0, 1)
    outside_energy = energy(outside_direction)
    spill = torch.where(outside_energy > 1e-8,
                        (energy(outside_error) / outside_energy.clamp_min(1e-8)).sqrt(), 0.).clamp(0, 1)
    orthogonal = error - inside_error - outside_error
    match = (1 + energy(orthogonal) / inside_energy).reciprocal()
    return inside * (1 - spill) * (.9 + .1 * match), inside, spill, match


@torch.no_grad()
def references(rt, data, scale, panel):
    if bool((data.mask == 1).all()):
        return panel[4], panel[5]
    diffuse = replace(data,mask=torch.ones_like(data.mask))
    with rt.mixer.scales({}):
        return tuple(trajectory(rt,data.x,data.tokens,predict=diffuse.predictor(rt,k,scale))[1] for k in (.5,1.))


def pair_score(panel, reference, mask, half_output, full_output):
    _, _, groups, off, half, full = panel
    a = scene_values(off,half,half_output,reference[0],mask)
    b = scene_values(off,full,full_output,reference[1],mask)
    scores = 100*(a[0]+2*b[0])/3
    return dict(score=scores.mean().item(),half_inside=a[1].mean().item(),full_inside=b[1].mean().item(),
                half_spill=a[2].mean().item(),full_spill=b[2].mean().item(),
                half_match=a[3].mean().item(),full_match=b[3].mean().item(),
                families={name:scores[groups==i].mean().item() for i,name in enumerate(GROUPS)})


@torch.no_grad()
def measure(rt, panel, ref, mask, strength, predictions):
    def predict(dose):
        if dose not in predictions:
            with rt.mixer.scales({VARIATION:dose}):
                predictions[dose] = trajectory(rt,panel[0],panel[1])[1]
        return predictions[dose]
    return dict(strength=strength, **pair_score(panel,ref,mask,predict(strength/2),predict(strength)))

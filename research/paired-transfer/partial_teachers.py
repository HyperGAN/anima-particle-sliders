"""Change only eleven of the sixteen exposed training teacher edits."""
from dataclasses import replace
import hashlib
import math

import torch

MIXTURES = ("half-aligned", "half-mixed")


def exposed_full_ids(seed):
    generator = torch.Generator().manual_seed(seed+830761)
    order = [torch.randperm(4, generator=generator).tolist() for _ in range(4)]
    extra_family = int(torch.randint(4,(1,),generator=generator))
    chosen = [family + 4*positions[0] for family,positions in enumerate(order)]
    chosen.append(extra_family + 4*order[extra_family][1])
    return sorted(chosen)


def shift_hash(value):
    return hashlib.sha256(value.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()


def apply(data, seed, mode):
    if mode not in MIXTURES or len(data.x)!=64 or data.field_effect is not None:
        raise ValueError("Partial teachers require the original caption-generated training fixtures")
    full = exposed_full_ids(seed)
    partial = [i for i in range(16) if i not in full]
    raw = data.shift[partial]
    if raw[...,4:].count_nonzero():
        raise ValueError("The registered nuisance direction requires the first four semantic coordinates")
    shift = data.shift.clone()
    altered = raw if mode=="half-aligned" else .5*raw + (math.sqrt(3)/2)*raw.roll(4,dims=-1)
    shift[partial] = .5*altered
    return replace(data,shift=shift), dict(mode=mode,full_ids=full,partial_ids=partial,
        original=shift_hash(data.shift[:16]),applied=shift_hash(shift[:16]))

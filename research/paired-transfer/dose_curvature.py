"""Test learned and prescribed dose curvature against an untrained feature-distance control."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from dose_shape import REGIMES, evaluate, fit, native
from effect_trials import Scenes, train_scale
from lumen_studio.comparison import PairedFormCritic
from toy import atomic_json, runtime

SEEDS = (24247, 42101, 42209)
ARMS = ('radial', 'learned-sign', 'radial-shuffled', 'untrained', 'bilinear')
SITES = ('0.5', '1.5', 'wrong-site', 'diffuse')


class CurvatureCritic(PairedFormCritic):
    def __init__(self, mode):
        super().__init__(8, 1., spectral_norm=True)
        self.mode = mode
        initial = 0. if mode == 'learned-sign' else math.log(math.expm1(.25))
        self.curvature = nn.Parameter(torch.tensor(initial))
        seq = torch.randperm(16, generator=torch.Generator().manual_seed(617))
        order = torch.empty_like(seq)
        order[seq] = seq.roll(1)
        self.register_buffer('site_order', order)

    def forward(self, response, condition):
        reference, neutral = (x.reshape_as(response) for x in condition.chunk(2, dim=1))
        candidate = reference + self.response_scale * response
        pairs = torch.cat((torch.cat((candidate, neutral), 1), torch.cat((reference, neutral), 1)), 0)
        rows = pairs.movedim(1, -1).reshape(len(pairs), -1, pairs.size(1))
        features = self.enc[:4](rows)
        first, second = self.enc[4](features).chunk(2)
        hc, hr = F.layer_norm(features, (self.width,)).chunk(2)
        context = hr[:, self.site_order] if self.mode == 'radial-shuffled' else hr

        def radius(h):
            return ((h - context).square().mean(-1) + 1e-4).sqrt()

        # Center at zero sample for both aligned and site-shuffled contexts.
        # A signed coefficient starts with zero curvature and learns its sign.
        weight = self.curvature.tanh() if self.mode == 'learned-sign' else F.softplus(self.curvature)
        return (first - second).mean((1, 2)) - weight * (radius(hc) - radius(hr)).mean(1)


def build(arm):
    if arm == 'bilinear':
        return PairedFormCritic(8, 1., spectral_norm=True, reference_head='aligned')
    return CurvatureCritic(arm)


def shortfall(row):
    return min(row['wins'][k] for k in SITES)


def run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).resolve().parent
    sources = [Path(__file__), code/'dose_shape.py', code.parents[1]/'lumen_studio/comparison.py']
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    spec = dict(seeds=SEEDS, regimes=REGIMES, arms=ARMS, sigma=.15, steps=64, train_scenes=64,
                heldout=128, timestep=650, eps_draws=16, effect='quadrant',
                design='D-only diagnostic. A radial term favours reference matching by construction. The learned-sign arm starts at zero curvature. Compare to untrained radial, site-shuffled and bilinear.',
                gate='For every seed and regime, minimum exact-dose win over half, 1.5, wrong-site and diffuse >=.80; advantage >=.15 over both trained controls on the worse of 1.5 and diffuse; mean over these four wins >=.10 above untrained radial. No diagnostic qualifies a generator.',
                source={p.name:digest(p) for p in sources})
    proto = folder/'protocol.json'
    if proto.exists() and json.loads(proto.read_text()) != json.loads(json.dumps(spec)):
        raise ValueError('Dose curvature protocol changed')
    atomic_json(proto, spec)
    if (folder/'decision.json').is_file():
        return
    rows = {}
    for seed in SEEDS:
        rt = runtime(seed, 'cpu')
        train = Scenes.make(seed + 10000, 64, rt.device, 'quadrant')
        held = Scenes.make(seed + 30000, 128, rt.device, 'quadrant')
        scale, *_ = train_scale(rt, train, 'quadrant')
        off, ref = native(rt, train, scale)
        eo, er, fields = native(rt, held, scale, True)
        rt.mixer.close()
        for regime in REGIMES:
            group = rows[f'{seed}/{regime}'] = {}
            for arm in ARMS:
                path = folder/str(seed)/regime/arm
                path.mkdir(parents=True, exist_ok=True)
                dest, state = path/'result.json', path/'critic.safetensors'
                if dest.exists():
                    row = json.loads(dest.read_text())
                    assert row['arm']==arm and row['seed']==seed and row['regime']==regime and digest(state)==row['weights_sha256']
                else:
                    if arm == 'untrained':
                        torch.manual_seed(seed + 415)
                        critic = build('radial')
                        # Estimate SN norms with frozen random weights. The stock trained
                        # heads likewise refresh these buffers on every forward pass.
                        with torch.no_grad():
                            cond = torch.cat((ref[:2].flatten(1), off[:2].flatten(1)), 1)
                            for _ in range(16):
                                critic(torch.zeros_like(ref[:2]), cond)
                        critic.eval()
                        trace = []
                    else:
                        critic, trace = fit(arm, regime, off, ref, 64, seed=seed, factory=build)
                    result = evaluate(critic, eo, er, fields, held.mask, seed=seed)
                    save_file({k:v.detach().contiguous() for k,v in critic.state_dict().items()}, str(state))
                    row = dict(seed=seed, regime=regime, arm=arm, evaluate=result, train_loss=trace,
                               curvature=float(critic.curvature.detach()) if isinstance(critic,CurvatureCritic) else None,
                               weights_sha256=digest(state))
                    atomic_json(dest, row)
                    print(seed, regime, arm, result['wins'], flush=True)
                group[arm] = row['evaluate']
    def passes(group, arm):
        a = group[arm]['wins']
        paired = lambda v:min(v['1.5'], v['diffuse'])
        return (shortfall(group[arm]) >= .8 and
                all(paired(a) - paired(group[c]['wins']) >= .15 for c in ('bilinear', 'radial-shuffled')) and
                sum(a[k] - group['untrained']['wins'][k] for k in SITES)/len(SITES) >= .10)
    eligible = {arm:all(passes(group, arm) for group in rows.values()) for arm in ('radial', 'learned-sign')}
    atomic_json(folder/'decision.json',dict(diagnostic=rows,eligible=eligible,solved=False,promoted=None))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    run(parser.parse_args().folder.resolve())

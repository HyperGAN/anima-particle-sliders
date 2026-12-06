"""Recompute the independent Cosmos confirmation and write the leaderboard attachment."""
import argparse
from pathlib import Path
from statistics import fmean

from confirm_local_spectral import NORM_ARMS, digest, register, summarize
from local_spectral_transfer import write
from reachability_screen import read


ATTACHMENT = 'anima-cycle28-cosmos-magnitude-confirmation.json'
PREREGISTERED = '2ced23dbba3355dab53b792a3cd32a8bf66148fdac67880002874b6ff3578468'


def artifact(root, discovery):
    rule = register(root, discovery)
    if digest(root/'protocol.json') != PREREGISTERED:
        raise ValueError('Unexpected confirmation registration')
    decision = summarize(root)
    if decision != read(root/'decision.json'):
        raise ValueError('The independent decision did not reproduce')
    return dict(registration_sha256=PREREGISTERED, registered_source='8e4a54b',
                protocol=rule, decision=decision)


def report(out):
    decision = out['decision']
    lines = ['## Independent confirmation on Cosmos magnitude transitions', '',
             'The original four-cell screen left one interval crossing the one-point margin. Six fresh Cosmos models and scene panels tested that cell alone, with a signed comparison between ordinary and spectrally normalized critic matrices. Each arm used 448 adversarial updates and its first effective encoder weights matched its partner. The primary score measures the nominal half/full dial transition on 128 held-out scenes per new seed.', '',
             '| Fresh seed | Nominal SN | Nominal no SN | Difference | Calibrated SN | Calibrated no SN |',
             '| ---: | ---: | ---: | ---: | ---: | ---: |']
    for pair in decision['pairs']:
        if 'delta' not in pair:
            lines.append(f'| {pair["seed"]} | Incomplete | Incomplete | — | — | — |')
            continue
        sn, free = (pair['arms'][a] for a in NORM_ARMS)
        lines.append(f'| {pair["seed"]} | {sn["unit"]["score"]:.3f} | {free["unit"]["score"]:.3f} | '
                     f'{pair["delta"]:+.3f} | {sn["selected"]["score"]:.3f} | {free["selected"]["score"]:.3f} |')
    lines += ['', 'The registered rule requires zero divergences, an above-floor mean (>1 point for at least one arm), four of six paired differences ≥−1, and a one-sided 95% lower bound above −1. Only these six new paired models enter that decision.', '']
    if 'delta' in decision:
        means = decision['nominal_means']
        lo, hi = decision['two_sided_t95']
        direction = decision['directional_95_limits']
        no_sn, sn = means[NORM_ARMS[1]], means[NORM_ARMS[0]]
        lines += [f'The mean nominal score was {sn:.3f} with SN and {no_sn:.3f} without SN on the 0–100 scale. The paired mean difference was {decision["delta"]:+.3f} (two-sided 95% interval [{lo:+.3f}, {hi:+.3f}]). The one-sided 95% lower bound was {direction[0]:+.3f}, and {decision["within_margin"]}/6 differences met the one-point margin. The registered outcome was **{decision["conclusion"].lower()}**.', '',
                  '| Secondary measure | SN | No SN |', '| --- | ---: | ---: |']
        for heading, section, field in [('Calibrated score','selected','score'),
                ('Half-strength projected gain','half','median_projected_gain'),
                ('Full-strength projected gain','full','median_projected_gain'),
                ('Half-strength spill','unit','half_spill'),('Full-strength spill','unit','full_spill')]:
            values = [fmean(p['arms'][a][section][field] for p in decision['pairs']) for a in NORM_ARMS]
            lines.append(f'| {heading} | {values[0]:.3f} | {values[1]:.3f} |')
    else:
        lines.append('A numerical failure prevented confirmation. The per-arm failure records are included in the attachment.')
    lines += ['', 'The original paired-MSE benchmark favored SN (0.1117 versus 0.3670). The local-effect studies use a different target, score, training data and budget. The production default retains spectral normalization.', '',
              f'[Full-precision paired scores and RAW hashes]({ATTACHMENT}) · [Three-seed local-effect screen](#does-the-cycle28-paired-critic-still-need-spectral-normalization-for-local-edits) · [Original paired-MSE benchmark](../FORMULATION_LEADERBOARD_PAIRED.md#matched-seeds) · [Registered confirmation](https://github.com/HyperGAN/anima-particle-sliders/blob/8e4a54b/research/paired-transfer/confirm_local_spectral.py)']
    return lines


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('discovery',type=Path)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    out=artifact(args.root,args.discovery)
    args.output.mkdir(parents=True,exist_ok=True)
    write(args.output/ATTACHMENT,out)
    (args.output/'leaderboard.md').write_text('\n'.join(report(out))+'\n')

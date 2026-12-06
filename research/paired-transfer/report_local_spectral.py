"""Verify all local-effect fit archives and produce the particle-sliders leaderboard entry."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
from statistics import fmean

from effect_trials import LOCAL_FIELDS, NORM_ARMS
from local_spectral_transfer import FAMILIES, path_for, protocol, summarize


SOURCE = '3f4888bdfd8f5d08d58236c7ae0cd548ccb013e7'
REGISTRATION = 'f579c696d54929bfa3abe106f8158797ac3079f2d1cb4962c86341e6636083a9'
ATTACHMENT = 'anima-cycle28-local-spectral.json'


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def artifact(root):
    rule = protocol(root)
    if digest(root/'protocol.json') != REGISTRATION:
        raise ValueError('The registration digest differs from its pre-fit record')
    decision = summarize(root)
    if decision != load(root/'decision.json'):
        raise ValueError('The published decision did not reproduce')
    receipts = []
    for key, cell in decision['cells'].items():
        family, effect = key.split('/')
        for pair in cell['pairs']:
            for arm, metrics in pair['arms'].items():
                path = path_for(root, family, effect, arm, pair['seed'])
                entry = dict(family=family, effect=effect, arm=arm, seed=pair['seed'])
                if 'failure' in metrics:
                    entry['failure'] = metrics['failure']
                else:
                    row = load(path)
                    folder = path.with_suffix('.weights')
                    assert row == load(folder/'result.json')
                    assert all(digest(folder/name) == h for name, h in row['archive'].items())
                    scoped = load(folder/'raw.scoped.json')
                    engine_meta = load(folder/'raw.engine.json')
                    opts = scoped['options']
                    assert scoped['selection'] == 'raw' and scoped['ema_decay'] is None
                    assert engine_meta['weights'] == 'live' and scoped['completed_steps'] == engine_meta['completed_steps'] == 448
                    assert scoped['native_RAW_sha256'] == engine_meta['sha256'] == row['archive']['raw.safetensors']
                    assert scoped['initialization']['completed_steps'] == 0 and scoped['initialization']['restored_from'] is None
                    assert (opts['seed'], opts['batch_size'], opts['sigma'], opts['response_scale'], opts['total_steps'],
                            opts['architecture'], opts['preset']) == (1, 2, .15, 1., 1024, 'anima-v2', 'unified_v17')
                    assert opts['learning_rates'] == dict(lr=.00075, d_lr_mult=12., prior_lr_mult=40.)
                    assert opts['geometry'] == row['geometry']
                    entry.update(archive=row['archive'], fit_result_sha256=digest(path),
                                 geometry=row['geometry'], time_seconds=row['seconds'],
                                 selected_weights=scoped['selection'], fresh_policy=scoped['initialization']['policy'],
                                 training_config_sha256=engine_meta['shared_training_config_sha256'],
                                 teacher_scale=row['train_norm'], training_selection=row['training_selection'],
                                 teacher_timesteps=row['teacher_timesteps'],
                                 protected_endpoint_max_error=row['paired_ablation']['protected_endpoint_max_error'],
                                 trained_spectral_hooks=row['paired_ablation']['trained_spectral_hooks'])
                receipts.append(entry)
    from particle_sliders import engine
    from lumen_studio import comparison
    pg_version = metadata.version('particlegan')
    if pg_version != '0.16.2':
        raise ValueError('Report with the same immutable engine runtime as the fits')
    provenance = dict(registration_sha256=REGISTRATION, source_commit=SOURCE, particlegan=pg_version,
                      product_critic_sha256=digest(Path(comparison.__file__)),
                      shared_engine_sha256=digest(Path(engine.__file__)))
    return dict(protocol=rule, provenance=provenance, decision=decision, fit_receipts=receipts)


def report(out):
    cells = out['decision']['cells']
    written = [r for r in out['fit_receipts'] if 'archive' in r]
    failed = len(out['fit_receipts']) - len(written)
    lines = ['## Does the cycle28 paired critic still need spectral normalization for local edits?', '',
             'Two randomly initialized native backbones learned synthetic edits at eight of sixteen sites. One teacher applies a signed saturating change at the top eight initial latent values. The other applies a centered magnitude change at the bottom eight. Every teacher step preserves the other sites exactly. The trained slider sees only the ordinary latent, timestep and caption.', '',
             'The 0–100 score measures how closely half and full dial strengths produce the corresponding desired changes inside the target and how much of the edit spills outside. Full strength carries twice the weight of half strength. The primary comparison uses the nominal dial on 128 held-out scenes per seed. A separate 64-scene set selects the secondary calibrated dial.', '',
             '| Backbone | Effect | SN | No SN | No SN − SN | Three paired differences | 95% paired interval | Pairs ≥ −1 | Above floor |',
             '| --- | --- | ---: | ---: | ---: | --- | --- | ---: | --- |']
    for key, cell in cells.items():
        family, effect = key.split('/')
        name = 'Cosmos' if family == FAMILIES[0] else 'U-Net'
        label = 'Upper signed' if effect == LOCAL_FIELDS[0] else 'Lower magnitude'
        if 'delta' not in cell:
            lines.append(f'| {name} | {label} | Incomplete | Incomplete | — | — | — | — | — |')
            continue
        sn, free = (cell['nominal_means'][k] for k in NORM_ARMS)
        ds = [p['delta'] for p in cell['pairs']]
        lo, hi = cell['paired_t95']
        pair_text = ', '.join(f'{d:+.3f}' for d in ds)
        lines.append(f'| {name} | {label} | {sn:.3f} | {free:.3f} | {cell["delta"]:+.3f} | '
                     f'{pair_text} | [{lo:+.3f}, {hi:+.3f}] | {sum(d >= -1 for d in ds)}/3 | '
                     f'{"Yes" if cell["above_floor"] else "No"} |')
    above = sum(cell.get('above_floor', False) for cell in cells.values())
    passed = sum(cell.get('adequate', False) for cell in cells.values())
    lines += ['', f'{len(written)} fits finished and {failed} recorded a divergence. The predeclared numerical criterion requires a mean difference of at least −1 point and at least two of three pairs within that margin in each cell, with zero divergences. {passed}/4 cells met the numerical margin. {above}/4 cleared the sensitivity floor of more than one nominal point for at least one arm. Each interval uses the three independently seeded frozen models as its units (paired t, two degrees of freedom).', '']
    if above < 4:
        lines.append('The low absolute transition scores leave the need for spectral normalization unresolved on the cells at the floor.')
    elif not out['decision']['adequate']:
        lines.append('Removing spectral normalization missed the registered adequacy criterion on these toy effects.')
    else:
        lines.append('The unnormalized critic met the registered three-seed criterion for these two toy effects on both backbones. Real-model effect transfer requires a separate comparison.')
    lines += ['', '| Backbone | Effect | Mean calibrated score (SN / no SN) | Full projected gain (SN / no SN) | Full spill (SN / no SN) |',
             '| --- | --- | ---: | ---: | ---: |']
    for key, cell in cells.items():
        family, effect = key.split('/')
        name = 'Cosmos' if family == FAMILIES[0] else 'U-Net'
        label = 'Upper signed' if effect == LOCAL_FIELDS[0] else 'Lower magnitude'
        if 'delta' not in cell:
            lines.append(f'| {name} | {label} | Incomplete | — | — |')
            continue
        measures = []
        for source, metric in [('selected', 'score'), ('full_direction', 'median_projected_gain'), ('unit', 'full_spill')]:
            values = [fmean(p['arms'][a][source][metric] for p in cell['pairs']) for a in NORM_ARMS]
            measures.append(' / '.join(f'{v:.3f}' for v in values))
        lines.append('| ' + ' | '.join((name, label, *measures)) + ' |')
    lines += ['', 'The two arms started from the same effective weights at the first encoder evaluation. The stock arm continued spectral power iteration on each encoder call. Both arms used the same cycle28 generator, width-128 paired critic, common-noise game, 0.15 noise scale, 448 updates and RAW selection. The teacher curve uses 16 exposed neutral trajectories. Global teacher magnitude is matched against the training panel of 64. Fit seeds and sampling match within pairs.', '',
             f'[Full-precision scores, matched deltas, gain, spill, source pins and RAW checksums]({ATTACHMENT}) · [Registered trainer](https://github.com/HyperGAN/anima-particle-sliders/tree/{SOURCE}/research/paired-transfer)']
    return lines


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = artifact(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/ATTACHMENT).write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    (args.output/'leaderboard.md').write_text('\n'.join(report(out)) + '\n')

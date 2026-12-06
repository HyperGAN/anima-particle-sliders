"""Measure what turning the dial from half to full adds on the original unseen scenes."""
import argparse
import hashlib
from pathlib import Path
from statistics import fmean

import torch

from effect_trials import Scenes, train_scale
from generator_rate_screen import EFFECTS, FRESH, record
from located_score import pair_score, references
from lumen_studio.particles import ParticleAdapter
from portable_critic_screen import check_pair
from reachability_screen import read, save
from toy import runtime, trajectory


def increment(half, full, target_half, target_full):
    actual = (full.double() - half.double()).flatten(1)
    target = (target_full.double() - target_half.double()).flatten(1)
    energy = target.square().sum(1)
    if not bool((energy > 1e-8).all()):
        raise ValueError("Unmeasurable teacher increment")
    projected = (actual * target).sum(1) / energy
    error = ((actual - target).square().sum(1) / energy).sqrt()
    return dict(projection=projected.tolist(), relative_error=error.tolist())


def summarize(values):
    gains = values["projection"]
    return dict(mean_gain=fmean(gains), same_direction=fmean(g > 0 for g in gains),
                at_least_half=fmean(g >= .5 for g in gains), mean_error=fmean(values["relative_error"]))


@torch.inference_mode()
def replay(folder, seed, effect, device):
    arms = ("baseline", "scalar-2x")
    files = {a: folder / effect / a / f"{seed}.json" for a in arms}
    proofs = {a: record(path, seed, effect, a, 448) for a, path in files.items()}
    check_pair(proofs)
    if any("score" not in proof for proof in proofs.values()):
        return dict(receipts=proofs, status="diverged")
    rt = runtime(seed, device)
    rt.identity = dict(rt.identity, protocol="multi-effect-v1")
    try:
        train, calibration, held = (Scenes.make(seed + offset, n, rt.device, effect)
                                   for offset, n in ((10000, 64), (20000, 64), (30000, 128)))
        data_hash = hashlib.sha256()
        for group in (train, calibration, held):
            for field in (group.x, group.tokens, group.mask, group.gate):
                data_hash.update(field.cpu().numpy().tobytes())
        scale, _, _ = train_scale(rt, train, effect)
        panel = held.panel(rt, scale)
        reference = references(rt, held, scale, panel)
        scores = {}
        for name, path in files.items():
            result = read(path)
            proof = proofs[name]
            if (data_hash.hexdigest() != proof["data"] or rt.identity != proof["model"]
                    or scale != result["train_norm"]["scale"]):
                raise ValueError("Reconstructed fit inputs differ")
            raw = path.with_suffix(".weights") / "raw.safetensors"
            adapter = (ParticleAdapter(rt.transformer, winner=True) if name == "baseline"
                       else ParticleAdapter.for_export(rt.transformer, raw))
            adapter = adapter.to(rt.device)
            adapter.load_export(raw, model_identity=rt.identity)
            rt.mixer.add(name, adapter)
            scores[name] = {}
            for mode in ("selected", "unit"):
                dial = result[mode]["strength"]
                outputs = []
                for dose in (dial / 2, dial):
                    with rt.mixer.scales({name: dose}):
                        outputs.append(trajectory(rt, held.x, held.tokens)[1])
                original = pair_score(panel, reference, held.mask, *outputs)["score"]
                if abs(original - result[mode]["score"]) > 1e-6:
                    raise ValueError("Held-out replay differs from the archived score")
                values = increment(*outputs, panel[4], panel[5])
                scores[name][mode] = dict(dial=dial, score=original, summary=summarize(values),
                                          per_scene=values)
            rt.mixer.close()
        return dict(status="measured", receipts=proofs, scores=scores)
    finally:
        rt.mixer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("confirmation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    rows = {s: {e: replay(args.confirmation, s, e, args.device) for e in EFFECTS} for s in FRESH}
    save(args.output, dict(rows=rows, measure="Project the generated half-to-full change onto the corresponding teacher change. A gain of one captures its full magnitude in that direction. Relative error also counts changes perpendicular to the effect.",
                           scope="Descriptive replay of all five confirmation backbones and three effects, with their original 128 held-out scenes per model and effect. No fit or dial reselection."))

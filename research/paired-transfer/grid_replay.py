"""Flatten or misplace the learned map while replaying the trained, frozen slider."""
import argparse
import hashlib
from pathlib import Path
from statistics import fmean

import torch
from effect_trials import Scenes, train_scale
from located_score import PROTOCOL, measure, references
from lumen_studio.particles import ParticleAdapter
from mask_free_noise_screen import DEV, EFFECTS
from portable_critic_screen import FULL, receipt
from reachability_screen import read
from toy import VARIATION, atomic_json, runtime


def change_map(mode, training_mean):
    def transform(module, inputs, output):
        edit, grid = output
        if mode == "uniform":
            replacement = grid.mean((-2, -1), keepdim=True).expand_as(grid)
        elif mode == "training_mean":
            replacement = training_mean.expand_as(grid)
        elif mode == "rotated":
            replacement = grid.flip((-2, -1))
        else:
            raise ValueError(mode)
        return edit, replacement
    return transform


@torch.no_grad()
def replay(path, seed, effect, device):
    proof = receipt(path, seed, effect, FULL)
    fit = read(path)
    rt = runtime(seed, device)
    rt.identity = dict(rt.identity, protocol="multi-effect-v1")
    try:
        train, calibration, held = (
            Scenes.make(seed + offset, count, rt.device, effect)
            for offset, count in ((10000, 64), (20000, 64), (30000, 128))
        )
        sha = hashlib.sha256()
        for scenes in (train, calibration, held):
            for tensor in (scenes.x, scenes.tokens, scenes.mask, scenes.gate):
                sha.update(tensor.cpu().numpy().tobytes())
        if sha.hexdigest() != proof["data"]:
            raise ValueError("Reconstructed scenes differ from the archived fit")
        scale, _, _ = train_scale(rt, train, effect)
        if scale != fit["train_norm"]["scale"]:
            raise ValueError("Reconstructed teacher scale differs")
        panel = held.panel(rt, scale)
        ref = references(rt, held, scale, panel)
        raw = path.with_suffix(".weights") / "raw.safetensors"
        model = ParticleAdapter.for_export(rt.transformer, raw).to(rt.device)
        model.load_export(raw, model_identity=rt.identity)
        rt.mixer.add(VARIATION, model)
        training_mean = model.field_blend.mask_for(train.tokens.float()).mean()
        dial = fit["selected"]["strength"]
        def score():
            return measure(rt, panel, ref, held.mask, dial, {})

        intact = score()
        if abs(intact["score"] - proof["score"]) > 1e-6:
            raise ValueError(f"Native replay differs: {intact['score']} vs {proof['score']}")
        scores = {"intact": intact}
        for mode in ("uniform", "training_mean", "rotated"):
            with model.field_blend.register_forward_hook(change_map(mode, training_mean)):
                scores[mode] = score()
        return dict(seed=seed, effect=effect, heldout_scenes=len(held.x), dial=dial,
                    raw_sha256=proof["raw"], data_sha256=proof["data"],
                    training_mean=training_mean.item(), scores=scores)
    finally:
        rt.mixer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    rows = []
    for seed in DEV:
        for effect in EFFECTS:
            path = args.reference / effect / FULL / f"{seed}.json"
            row = replay(path, seed, effect, args.device)
            rows.append(row)
            print(seed, effect, {k: round(v["score"], 3) for k, v in row["scores"].items()}, flush=True)
    def means(group):
        return {mode: fmean(row["scores"][mode]["score"] for row in group)
                for mode in ("intact", "uniform", "training_mean", "rotated")}
    atomic_json(args.output, dict(protocol=PROTOCOL, recipe=FULL, rows=rows,
                                  effects={e: means([r for r in rows if r["effect"] == e]) for e in EFFECTS},
                                  mean=means(rows)))


if __name__ == "__main__":
    main()

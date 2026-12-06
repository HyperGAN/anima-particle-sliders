"""Replay a frozen Cosmos caption edit on a U-Net at the original calibrated dial."""
import argparse
import hashlib
from functools import lru_cache
from pathlib import Path
from statistics import fmean
import torch

from effect_trials import EFFECTS, Scenes, train_scale
from located_score import PROTOCOL, pair_score, references
from lumen_studio.particles import ParticleAdapter
from mask_free_noise_screen import DEV
from portable_critic_screen import FULL, receipt
from reachability_screen import read
from scalar_gain_screen import SCALAR_GAIN
from toy import COSMOS, UNET, atomic_json, runtime, trajectory


@torch.no_grad()
def run(path, seed, effect, arm, device):
    proof = receipt(path, seed, effect, arm)
    if "score" not in proof:
        return dict(seed=seed, effect=effect, arm=arm, diverged=proof)
    fit = read(path)
    if proof["model"] != dict(model=COSMOS, seed=seed, protocol="multi-effect-v1"):
        raise ValueError("Source checkpoint is not a matched Cosmos fit")
    source = runtime(seed, device, COSMOS)
    target = runtime(seed, device, UNET)
    source.identity = dict(source.identity, protocol="multi-effect-v1")
    try:
        raw = path.with_suffix(".weights") / "raw.safetensors"
        model = ParticleAdapter.for_export(source.transformer, raw).to(device)
        model.load_export(raw, model_identity=source.identity)
        train, cal, held = (Scenes.make(seed + offset, count, source.device, effect)
                            for offset, count in ((10000, 64), (20000, 64), (30000, 128)))
        sha = hashlib.sha256()
        for split in (train, cal, held):
            for tensor in (split.x, split.tokens, split.mask, split.gate):
                sha.update(tensor.cpu().numpy().tobytes())
        if sha.hexdigest() != proof["data"]:
            raise ValueError("Source scene arrays differ")
        dial = fit["selected"]["strength"]
        def scorer(rt, data, scale):
            panel = data.panel(rt, scale)
            ref = references(rt, data, scale, panel)
            edit, gain = model.field_blend(data.tokens.float(), model.branches[0], model.particles)
            def score(half, full):
                return pair_score(panel, ref, data.mask, half, full)["score"]
            if score(panel[4], panel[5]) != 100. or score(panel[3], panel[3]) != 0.:
                raise ValueError("Reference controls failed")
            @lru_cache(maxsize=None)
            def at(dose):
                moved = data.tokens.float() + dose * edit
                def field(x, t, neutral):
                    off = rt.predict(x, t, neutral)
                    on = rt.predict(x, t, moved)
                    return (off + gain * (on - off)).to(rt.dtype).float()
                return trajectory(rt, data.x, data.tokens, predict=field)[1]
            return lambda strength: score(at(strength/2), at(strength))

        source_scale, _, _ = train_scale(source, train, effect)
        original = dict(score=scorer(source, held, source_scale)(dial), teacher_scale=source_scale)
        if abs(original["score"] - proof["score"]) > 1e-6:
            raise ValueError("Replayed Cosmos output differs from the native trained slider")
        target_scale, _, _ = train_scale(target, train, effect)
        calibration = scorer(target, cal, target_scale)
        gains = [row["strength"] for row in fit["calibration"]]
        curve = [dict(strength=g, score=calibration(g)) for g in gains]
        calibrated = max(curve, key=lambda r:(r["score"], -r["strength"]))["strength"]
        test = scorer(target, held, target_scale)
        return dict(seed=seed, effect=effect, arm=arm, raw=proof["raw"], data=proof["data"], dial=dial,
                    source=original, transferred=dict(score=test(dial), teacher_scale=target_scale),
                    recalibrated=dict(score=test(calibrated), strength=calibrated, calibration=curve),
                    reversed_direction=dict(score=test(-dial), strength=-dial))
    finally:
        source.mixer.close()
        target.mixer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=(FULL, SCALAR_GAIN), required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    rows = []
    for seed in DEV:
        for effect in EFFECTS:
            path = args.inputs / effect / args.arm / f"{seed}.json"
            row = run(path, seed, effect, args.arm, args.device)
            rows.append(row)
            print(seed, effect, row.get("source"), row.get("transferred"), flush=True)
    def means(group):
        return {key: fmean(row[key]["score"] for row in group) if all(key in row for row in group) else None
                for key in ("source", "transferred", "recalibrated", "reversed_direction")}
    atomic_json(args.output, dict(metric=PROTOCOL, arm=args.arm, rows=rows, mean=means(rows),
                                  effects={effect: means([row for row in rows if row["effect"] == effect])
                                           for effect in EFFECTS},
                                  scope="Cosmos-trained generator, same frozen caption features, same calibrated dial, "
                                        "128 held-out scenes per fit. The U-Net has independent native fields. "
                                        "The primary transfer score keeps the Cosmos dial. Secondary controls reverse the edit "
                                        "at that dial or reselect the dial on 64 independent U-Net calibration scenes. "
                                        "No target-backbone optimizer update."))


if __name__ == "__main__":
    main()

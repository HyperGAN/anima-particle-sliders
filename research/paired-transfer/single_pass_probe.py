"""Remove the neutral forward from frozen scalar generators and measure both dial endpoints."""
import argparse
from functools import lru_cache
import hashlib
from pathlib import Path
from statistics import fmean
import time

import torch
from effect_trials import EFFECTS, Scenes, train_scale
from located_score import PROTOCOL, pair_score, references
from lumen_studio.particles import ParticleAdapter
from mask_free_noise_screen import DEV
from portable_critic_screen import receipt
from reachability_screen import read
from scalar_gain_screen import SCALAR_GAIN
from toy import COSMOS, VARIATION, atomic_json, runtime, trajectory


@torch.no_grad()
def case(path, seed, effect, device):
    proof = receipt(path, seed, effect, SCALAR_GAIN)
    if "score" not in proof:
        return dict(seed=seed, effect=effect, diverged=proof)
    rt = runtime(seed, device)
    rt.identity = dict(rt.identity, protocol="multi-effect-v1")
    try:
        if proof["model"] != rt.identity or rt.identity["model"] != COSMOS:
            raise ValueError("Expected the trained Cosmos generator")
        fit = read(path)
        raw = path.with_suffix(".weights") / "raw.safetensors"
        model = ParticleAdapter.for_export(rt.transformer, raw).to(device)
        model.load_export(raw, model_identity=rt.identity)
        rt.mixer.add(VARIATION, model)
        train, cal, held = (Scenes.make(seed + offset, count, rt.device, effect)
                            for offset,count in ((10000,64),(20000,64),(30000,128)))
        sha = hashlib.sha256()
        for data in (train,cal,held):
            for tensor in (data.x,data.tokens,data.mask,data.gate):
                sha.update(tensor.cpu().numpy().tobytes())
        if sha.hexdigest() != proof["data"]:
            raise ValueError("Different calibration or evaluation data")
        scale, _, _ = train_scale(rt, train, effect)
        dial = fit["selected"]["strength"]

        def measurements(data):
            panel = data.panel(rt, scale)
            ref = references(rt, data, scale, panel)
            edit, gain = model.field_blend(data.tokens, model.branches[0], model.particles)
            if gain.ndim != 0:
                raise ValueError("Expected a single field gain")
            def score(half, full):
                return pair_score(panel, ref, data.mask, half, full)
            if score(panel[4],panel[5])["score"] != 100. or score(panel[3],panel[3])["score"] != 0.:
                raise ValueError("Failed dose controls")
            @lru_cache(maxsize=None)
            def endpoint(strength):
                caption = data.tokens + strength * edit
                with rt.mixer.scales({}):
                    return trajectory(rt, data.x, caption)[1]
            def single(strength):
                return score(endpoint(strength/2), endpoint(strength))
            return panel, score, single, gain.item()

        _, _, choose, cal_gain = measurements(cal)
        panel, score, single, gain = measurements(held)
        if gain != cal_gain:
            raise ValueError("A scalar gain cannot depend on the caption")
        def native(strength):
            with rt.mixer.scales({VARIATION:strength}):
                return trajectory(rt, held.x, held.tokens)[1]
        baseline = score(native(dial/2), native(dial))
        if abs(baseline["score"] - proof["score"]) > 1e-6:
            raise ValueError("Two-forward replay differs from the native archive")
        curve = [dict(strength=r["strength"], score=choose(r["strength"])["score"]) for r in fit["calibration"]]
        chosen = max(curve, key=lambda v:(v["score"], -v["strength"]))["strength"]
        return dict(seed=seed, effect=effect, data=proof["data"], raw=proof["raw"], gain=gain,
                    original_dial=dial, matched_dial=gain*dial, selected_dial=chosen, calibration=curve,
                    intact=baseline, same_dial=single(dial), first_order_matched=single(gain*dial),
                    recalibrated=single(chosen))
    finally:
        rt.mixer.close()


MODES = ("intact", "same_dial", "first_order_matched", "recalibrated")


def main(root, out, device, seeds):
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    for seed in seeds:
        for effect in EFFECTS:
            path = root / effect / SCALAR_GAIN / f"{seed}.json"
            while not (path.exists() or path.with_suffix(".diverged.json").exists()):
                time.sleep(15)
            row = case(path,seed,effect,device)
            atomic_json(out / f"{seed}-{effect}.json", row)
            rows.append(row)
            print(seed,effect,{k:round(row[k]["score"],3) for k in MODES if k in row},flush=True)
    def means(group):
        return {mode:fmean(r[mode]["score"] for r in group) if all(mode in r for r in group) else None for mode in MODES}
    atomic_json(out / "result.json", dict(protocol=PROTOCOL, seeds=list(seeds), rows=rows, means=means(rows),
                effects={e:means([r for r in rows if r["effect"]==e]) for e in EFFECTS}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    main(args.root,args.output,args.device,DEV)

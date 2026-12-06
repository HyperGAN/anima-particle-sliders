"""Test whether a grid-free edit learns more when different caption positions can change strength."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from statistics import fmean
import sys

import torch
from safetensors.torch import load_file

from effect_trials import BIN_GAIN, SCALAR_GAIN
from generator_rate_screen import DEV, EFFECTS
from located_score import PROTOCOL
from located_screen import digest
from portable_critic_screen import check_pair, receipt
from reachability_screen import HERE, PRODUCT, launch_fit, read, save

CONFIRMATION = (89119, 89333, 89531, 89707, 89917, 90127, 90313, 90529, 90709)


def compare(stock, candidate, seed, effect, steps):
    pair = {arm: receipt(path, seed, effect, recipe, steps, generator_rate_factor=2)
            for arm, path, recipe in (("stock", stock, SCALAR_GAIN), ("bins", candidate, BIN_GAIN))}
    check_pair(pair)
    if any("score" not in row for row in pair.values()):
        return pair
    base, bins = pair.values()
    if (base["initial_state"]["generator"] != bins["initial_state"]["common_generator"]
            or base["initial_state"]["critic"] != bins["initial_state"]["critic"]
            or base["sigma"] != bins["sigma"]):
        raise ValueError("Shared generator tensors, critic or noise differ before training")
    for arm, path in (("stock",stock), ("bins",candidate)):
        record = read(path)
        if record["geometry"]["spatial_mask"] or record["geometry"]["field_gain"] != "one-learned-scalar":
            raise ValueError("Caption redistribution changed the response-field geometry")
        pair[arm]["unit"] = record["unit"]["score"]
    if read(candidate)["geometry"]["caption_gain"] != "centered-four-bin-log-gains":
        raise ValueError("Missing caption-bin generator")
    weights = load_file(candidate.with_suffix(".weights")/"raw.safetensors")["field_blend.bin_weights"]
    centered = weights.double() - weights.double().mean(dim=0, keepdim=True)
    if weights.shape != (4,16) or not torch.isfinite(centered).all():
        raise ValueError("Invalid saved caption-bin weights")
    bins["centered_bin_weight_rms"] = centered.square().mean().sqrt().item()
    return pair


def check_pilot(stock, candidate):
    pair = compare(stock,candidate,75131,"constant",1)
    if pair["stock"]["score"] != pair["bins"]["score"]:
        raise ValueError("The initial one-update score differs")
    for f in ("raw.safetensors", "critic.safetensors"):
        source = load_file(stock.with_suffix(".weights")/f)
        trial = load_file(candidate.with_suffix(".weights")/f)
        if f == "raw.safetensors":
            added = trial.pop("field_blend.bin_weights")
            if added.shape != (4,16) or added.count_nonzero().item():
                raise ValueError("Unexpected caption-bin initialization")
        if source.keys()!=trial.keys() or any(not torch.equal(x,trial[k]) for k,x in source.items()):
            raise ValueError("The new path changed common tensors on the first update")
    return pair


def phase(root, controls, seeds, gpu, workers):
    def run(item):
        seed, effect = item
        file = f"{seed}.json"
        dest = root/effect/BIN_GAIN/file
        dest.parent.mkdir(exist_ok=True, parents=True)
        if not dest.exists() and not dest.with_suffix(".diverged.json").exists():
            cmd = [sys.executable, "-u", str(HERE/"effect_trials.py"), "--recipe", BIN_GAIN,
                   "--effect", effect, "--seed", str(seed), "--generator-rate-factor", "2",
                   "--steps", "448", "--located", "--extended", "--output", str(dest)]
            with dest.with_suffix(".log").open("a") as log:
                launch_fit(cmd,gpu,dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),log)
        return seed, effect, compare(controls/effect/"scalar-2x"/file, dest, seed, effect, 448)
    rows = {str(s): {} for s in seeds}
    with ThreadPoolExecutor(workers) as pool:
        for seed,effect,cell in pool.map(run, [(s,e) for s in seeds for e in EFFECTS]):
            rows[str(seed)][effect] = cell
    save(root/"evidence.json", rows)
    return rows


def differences(rows):
    cells = [c for seed in rows.values() for c in seed.values()]
    if any("score" not in arm for c in cells for arm in c.values()):
        return dict(complete=False)
    seeds = {s: fmean(c["bins"]["score"]-c["stock"]["score"] for c in effects.values()) for s,effects in rows.items()}
    return dict(complete=True, by_seed=seeds, mean=fmean(seeds.values()), wins=sum(d>0 for d in seeds.values()),
                unit_mean=fmean(c["bins"]["unit"]-c["stock"]["unit"] for c in cells),
                effects={e:fmean(v[e]["bins"]["score"]-v[e]["stock"]["score"] for v in rows.values()) for e in EFFECTS})


def main(root, sources, gpu, workers):
    root.mkdir(exist_ok=True,parents=True)
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rule = dict(metric=PROTOCOL, development=list(DEV), confirmation=list(CONFIRMATION), effects=list(EFFECTS),
                    rate_factor=2, updates=448, batch=2, horizon=1024, gpu=gpu,
                    hypothesis="Keep one spatially uniform field gain. Add 64 zero-initialized weights on the existing caption hidden layer. Redistribute log edit strength across four caption positions while preserving its mean.",
                    gate="Advance only with at least one additional calibrated point overall and two of three development wins, with at most one point lost at the nominal dial. On nine other backbones require at least one point overall, seven wins and the same nominal tolerance. Record every divergence.",
                    source={str(f.relative_to(PRODUCT)):digest(f) for f in (Path(__file__), HERE/"effect_trials.py",
                            HERE/"portable_critic_screen.py", PRODUCT/"lumen_studio/particles.py",
                            PRODUCT/"lumen_studio/shared_displacement.py", PRODUCT/"lumen_studio_scoped/training.py")})
        prior = root/"protocol.json"
        if prior.exists() and read(prior)!=rule:
            raise ValueError("Caption-bin study changed")
        save(prior,rule)
        pilot = check_pilot(sources/"cycle-scalar-rates-pilot/rate-2.json", sources/"cycle-caption-bin-gain-pilot/candidate.json")
        save(root/"pilot.json",pilot)
        def passes(s,n):
            return s["complete"] and s["mean"]>=1 and s["wins"]>=n and s["unit_mean"]>=-1
        dev = differences(phase(root/"development",sources/"cycle-scalar-rates/448",DEV,gpu,workers))
        fresh = None
        if passes(dev,2):
            fresh = differences(phase(root/"confirmation",sources/"cycle-independent-scalar-rates/independent",CONFIRMATION,gpu,workers))
        save(root/"decision.json",dict(development=dev,confirmation=fresh,prefer_bin_gains=fresh is not None and passes(fresh,7)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("sources",type=Path)
    p.add_argument("--gpu",type=int,choices=(0,1),default=1)
    p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    main(a.output,a.sources,a.gpu,a.workers)

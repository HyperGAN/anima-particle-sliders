"""Measure native transition reach for ideal support at unit versus calibrated spatial mass."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import math
import os
from pathlib import Path
from statistics import fmean
import sys

import torch

from effect_trials import Scenes, train_scale
from located_score import PROTOCOL, pair_score, references
from located_screen import digest
from reachability_screen import EFFECTS, HERE, launch_fit, read, save
from toy import runtime, trajectory

SEEDS = (46301, 46411)


def log_grid(start, end, n):
    return sorted({1., *(math.exp(math.log(start) + i*(math.log(end)-math.log(start))/(n-1)) for i in range(n))})


DOSES = log_grid(.1, 4., 25)
MASSES = log_grid(.25, 2., 15)


@torch.no_grad()
def native_scores(rt, data, panel, refs, support, pairs):
    # Fold the candidate policies and half/full doses into the independent scene batch.
    batch = len(data.x)
    device = data.x.device
    k = torch.tensor([d*f for _, d in pairs for f in (.5, 1.)], device=device)
    mass = torch.tensor([a for a, _ in pairs for _ in range(2)], device=device)
    copies = len(k)
    neutral = data.tokens.repeat(copies, 1, 1)
    shift = data.shift * data.gate[:,None,None]
    edit = (data.tokens[None] + k[:,None,None,None]*shift[None]).reshape_as(neutral)
    physical = (mass[:,None,None,None,None,None]*support[None]).flatten(0,1)
    def field(x, t, _):
        off = rt.predict(x, t, neutral)
        on = rt.predict(x, t, edit)
        return (off + physical * (on - off)).to(rt.dtype)
    latent = data.x.repeat(copies, 1, 1, 1, 1)
    end = trajectory(rt, latent, neutral, predict=field)[1]
    end = end.reshape(len(pairs), 2, batch, *data.x.shape[1:])
    return [pair_score(panel, refs, data.mask, half, full) for half, full in end]


def witness(folder, seed, effect, device):
    rt = runtime(seed, device)
    try:
        train = Scenes.make(seed+10000, 64, rt.device, effect)
        scale, _, _ = train_scale(rt, train, effect)
        def split(offset, count):
            data = Scenes.make(seed+offset, count, rt.device, effect)
            panel = data.panel(rt, scale)
            support = data.mask / data.mask.mean(dim=(1,2,3,4), keepdim=True)
            return data, panel, references(rt, data, scale, panel), support
        cal = split(20000, 64)
        teacher_mass = (cal[0].mask.flatten(1).mean(1) * scale).unique()
        if teacher_mass.numel() != 1:
            raise ValueError("This witness assumes a common physical mask mass within each slider")
        teacher_pair = (teacher_mass.item(), 1.)
        # Validate batching, dose placement and the four-step model against the exact teacher first.
        exact_cal = native_scores(rt, *cal, [teacher_pair, (1., 1.)])[0]["score"]
        if exact_cal < 99.99:
            raise ValueError(f"Batched exact teacher failed calibration replay {exact_cal}")
        curve = []
        pairs = list(product(MASSES, DOSES))
        for i in range(0, len(pairs), 4):
            group = pairs[i:i+4]
            scores = native_scores(rt, *cal, group)
            curve.extend(dict(mass=a, dose=d, score=r["score"]) for (a,d),r in zip(group,scores))
        def best(rows):
            return max(rows, key=lambda r:(r["score"], -abs(math.log(r["mass"])), -r["dose"]))
        chosen = dict(unit=best(r for r in curve if r["mass"]==1), scaled=best(curve))
        held = split(30000, 128)
        selected = [(row["mass"], row["dose"]) for row in chosen.values()]
        result = dict(zip(("unit","scaled","exact"), native_scores(rt, *held, [*selected,teacher_pair])))
        if result["exact"]["score"] < 99.99:
            raise ValueError(f"Native held-out exact teacher failed {result['exact']['score']}")
        data,panel,refs,support = held
        wrong = support.roll((2,2),dims=(-2,-1))
        if effect == "quadrant" and torch.any(data.mask * wrong != 0):
            raise ValueError("Negative support overlaps the true quadrant")
        result["permuted_support"] = native_scores(rt, data, panel, refs, wrong, selected[1:])[0]
        if effect != "quadrant" and abs(result["permuted_support"]["score"]-result["scaled"]["score"])>1e-5:
            raise ValueError("Permuting a uniform support changed its prediction")
        save(folder / f"{effect}-{seed}.json", dict(seed=seed, effect=effect, diagnostic=True, exact_mass=teacher_pair[0],
             selected=chosen, heldout=result, calibration=curve, exact_cal=exact_cal))
        print(effect,seed,{k:round(v["score"],3) for k,v in result.items()},flush=True)
    finally:
        rt.mixer.close()


def main(folder, shams):
    receipt = read(folder / "neon/receipt.json")
    if digest(folder / "neon/answer.md")!=receipt["answer_sha256"] or receipt["reported_model"]!="google/gemini-4-neon":
        raise ValueError("Unverified Neon design")
    for name in ("located_score.py", "toy.py", "located_shams.py"):
        if digest(HERE/name) != read(shams)["source"][name]:
            raise ValueError("Canonical located benchmark changed")
    spec = dict(primary=PROTOCOL, seeds=list(SEEDS), effects=list(EFFECTS), doses=DOSES, masses=MASSES,
        shams=digest(shams), neon=receipt["answer_sha256"], diagnostic=True, source=digest(Path(__file__)),
        application="One global scalar per independently fitted effect and backbone. The 25-dose and 15-mass log grids "
        "include exact unit values as nested anchors. Wrong support rotates both axes by two sites. An oracle intervention "
        "is never a qualifying result. Only an adversarial comparison could establish trainability.")
    path=folder/"protocol.json"
    if path.exists() and read(path)!=spec: raise ValueError("Mask mass protocol differs")
    save(path,spec)
    def worker(slot):
        seed=SEEDS[slot]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(slot))
        for effect in EFFECTS:
            result=folder/f"{effect}-{seed}.json"
            if not result.exists():
                with result.with_suffix(".log").open("a") as log:
                    launch_fit([sys.executable,"-u",str(Path(__file__).resolve()),str(folder),str(shams),
                                "--effect",effect,"--seed",str(seed)],slot,env,log)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(worker, range(2)))
    rows={s:{e:read(folder/f"{e}-{s}.json") for e in EFFECTS} for s in SEEDS}
    means={s:{k:fmean(r["heldout"][k]["score"] for r in values.values()) for k in ("unit","scaled","exact")} for s,values in rows.items()}
    spatial={s:values["quadrant"]["heldout"] for s,values in rows.items()}
    gates={s:dict(gain=r["scaled"]["score"]-r["unit"]["score"]>=15, reaches=r["scaled"]["score"]>=90,
                  negative=r["permuted_support"]["score"]<=25, unit_below_90=r["unit"]["score"]<90) for s,r in spatial.items()}
    save(folder/"decision.json",dict(solved=False, promoted=None, diagnostic=True, mean=means, quadrant=gates,
        needs_native_preflight=all(all(x.values()) for x in gates.values())))
    print("Held-out diagnostic",means,gates,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("shams",type=Path)
    p.add_argument("--seed",type=int)
    p.add_argument("--effect",choices=EFFECTS)
    args=p.parse_args()
    if args.effect: witness(args.folder,args.seed,args.effect,"cuda:0")
    else: main(args.folder.resolve(),args.shams.resolve())

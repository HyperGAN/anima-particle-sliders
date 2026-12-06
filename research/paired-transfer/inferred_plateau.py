"""Test inferred contiguous and unstructured flat supports using frozen native caption edits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean
import fcntl
import os
import sys

import torch

from located_screen import digest
from reachability_screen import HERE, PRODUCT, launch_fit, read, save
from spatial_mixture_replay import DOSES, frozen_evaluator

SEEDS = (46301, 46411)
RATIOS = (.15, .3, .5, .7, .9)
POLICIES = ("interval", "topk")


def peak_interval(logits, ratio):
    """Connected superlevel component containing the highest-scoring coordinate."""
    if not 0 < ratio <= 1:
        raise ValueError("Ratio must lie in (0, 1]")
    peak_value, peak_index = logits.max(dim=1, keepdim=True)
    eligible = (logits - peak_value).exp() >= ratio
    components = (~eligible).int().cumsum(1)
    return eligible & (components == components.gather(1, peak_index))


def plateau_masks(logits, ratio):
    rows = peak_interval(logits.mean(2), ratio)
    cols = peak_interval(logits.mean(1), ratio)
    rectangle = rows[:, :, None] & cols[:, None, :]
    n = rectangle.flatten(1).sum(1)
    flat = logits.flatten(1)
    indices = flat.argsort(descending=True, stable=True)
    ranks = torch.empty_like(indices)
    ranks.scatter_(1, indices, torch.arange(flat.shape[1], device=flat.device).expand_as(indices))
    top = (ranks < n[:, None]).reshape_as(rectangle)
    scale = flat.shape[1] / n[:, None, None]
    return {"interval": rectangle * scale, "topk": top * scale}


def extent(mask, truth):
    prob = mask.flatten(1) / mask.flatten(1).sum(1, keepdim=True)
    region = prob * truth.flatten(1)
    mass = region.sum(1)
    effective = mass.square() / region.square().sum(1).clamp_min(1e-12)
    return dict(area=(prob > 0).float().sum(1).mean().item(), mass=mass.mean().item(),
                effective_sites=effective.mean().item())


@torch.no_grad()
def single(folder, original, prior, seed, phase):
    f = original/"quadrant/simplex-mix"/f"{seed}.json"
    previous = read(prior/"quadrant.json")["spatial"]["rows"][str(seed)]
    with frozen_evaluator(f, phase) as (ev, meta, _):
        if meta["raw_sha"] != previous["weights"] or meta["fit_sha"] != previous["data"]:
            raise ValueError("Frozen adapter does not match matched spatial controls")
        if phase == "calibration":
            rows = {}
            for ratio in RATIOS:
                masks = plateau_masks(ev.temperature * ev.logits, ratio)
                rows[str(ratio)] = {}
                for policy in POLICIES:
                    curve = ev.evaluate(masks[policy][:,None,None], DOSES)
                    rows[str(ratio)][policy] = max(curve, key=lambda r: (r["score"], -r["strength"]))
            save(folder/f"{phase}-{seed}.json", dict(**meta, by_ratio=rows))
            return
        choice = read(folder/"choice.json")
        cal = folder/f"calibration-{seed}.json"
        if digest(cal) != choice["calibrations"][str(seed)]:
            raise ValueError("Threshold or calibration changed after selection")
        ratio = choice["ratio"]
        masks = plateau_masks(ev.temperature * ev.logits, ratio)
        fixed = read(cal)["by_ratio"][str(ratio)]
        pure = read(prior/"replay/quadrant"/f"calibration-{seed}.json")["policies"]["pure-1"]["selected"]
        rows = {}
        for law, m in {**masks, "pure": ev.mask("pure", 1)[:,0,0]}.items():
            d = (pure if law == "pure" else fixed[law])["strength"]
            m = m[:,None,None]
            midpoint, full = ev.evaluate(m, (d/2, d), detailed=True)
            swapped = ev.evaluate(m[ev.donor], (d,))[0]
            rows[law] = dict(score=full["score"], strength=d, drop=full["score"]-swapped["score"],
                half_gain=midpoint["diagnostics"]["median_projected_gain"],
                full_gain=full["diagnostics"]["median_projected_gain"],
                energy_inside=full["diagnostics"]["output_energy_in_region"], **extent(m, ev.data.mask))
        if abs(rows["pure"]["score"] - previous["held_pure"]) > 1e-5:
            raise ValueError("Unmodified pure mask failed to reproduce")
        save(folder/f"{phase}-{seed}.json", dict(**meta, by_policy=rows, ratio=ratio,
             unequal_sites=(masks["interval"] != masks["topk"]).float().mean().item()))


def run(folder, original, prior):
    lock = (folder/"run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = read(folder/"neon/receipt.json")
    assert receipt["reported_model"] == "google/gemini-4-neon" and digest(folder/"neon/answer.md") == receipt["answer_sha256"]
    protocol = dict(seeds=list(SEEDS), ratios=list(RATIOS), strengths=list(DOSES), source=digest(Path(__file__)),
        parent=digest(HERE/"spatial_mixture_replay.py"), prior=digest(prior/"quadrant.json"), neon=receipt["answer_sha256"],
        rule="Choose a common peak-relative threshold by mean calibration score of both policies on both backbones; "
        "each seed and policy has its own independent calibration-only dose. Interval and top-k have identical per-scene "
        "support cardinality and mass. Compare held-out native half/full at locked doses. At least +2 vs pure on both "
        "backbones with positive dose response advances geometry. Otherwise investigate scene-dependent gain.")
    if (folder/"protocol.json").exists() and read(folder/"protocol.json") != protocol:
        raise ValueError("Sealed experiment changed")
    save(folder/"protocol.json", protocol)
    if (folder/"decision.json").exists():
        return
    def stage(phase):
        def job(item):
            gpu, seed = item
            dest = folder/f"{phase}-{seed}.json"
            if not dest.exists():
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
                with dest.with_suffix(".log").open("a") as log:
                    launch_fit([sys.executable, "-u", __file__, str(folder), str(original), str(prior),
                                "--seed", str(seed), "--phase", phase], gpu, env, log)
            q = read(dest)
            if (q["seed"], q["phase"]) != (seed, phase):
                raise ValueError("Result has incorrect seed or stage")
            return q
        with ThreadPoolExecutor(2) as pool:
            return list(pool.map(job, enumerate(SEEDS)))
    cal = stage("calibration")
    ratio = max(RATIOS, key=lambda t: fmean(r["by_ratio"][str(t)][p]["score"] for r in cal for p in POLICIES))
    choice = dict(ratio=ratio, calibrations={str(s):digest(folder/f"calibration-{s}.json") for s in SEEDS})
    if (folder/"choice.json").exists() and read(folder/"choice.json") != choice:
        raise ValueError("Frozen threshold changed")
    save(folder/"choice.json", choice)
    held = stage("heldout")
    rows = {str(q["seed"]): q["by_policy"] for q in held}
    eligible = {p:all(r[p]["score"] >= r["pure"]["score"] + 2 and r[p]["full_gain"] > r[p]["half_gain"] > 0
                      for r in rows.values()) for p in POLICIES}
    save(folder/"decision.json", dict(diagnostic=True, solved=False, promoted=None, eligible=eligible,
         ratio=ratio, rows=rows, different_sites={str(q["seed"]):q["unequal_sites"] for q in held}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "original", "prior"):
        p.add_argument(arg, type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--phase", choices=("calibration", "heldout"))
    a = p.parse_args()
    if a.seed is None:
        run(a.folder, a.original, a.prior)
    else:
        single(a.folder, a.original, a.prior, a.seed, a.phase)

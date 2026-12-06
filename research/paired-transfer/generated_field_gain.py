"""Test whether a slider's own change in the frozen model output carries useful local gain information."""
import argparse
import hashlib
import math
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import torch

from effect_trials import Scenes, train_scale
from generator_rate_screen import DEV, EFFECTS
from located_score import pair_score, references
from located_screen import digest
from lumen_studio.particles import ParticleAdapter
from reachability_screen import HERE, PRODUCT, read, save
from studio_trajectory_screen import checked_fit
from time_gain_headroom import DIALS, make_cache
from toy import VARIATION, runtime, trajectory

MODES = ("original", "constant", "aligned", "shifted")
SLOPES = tuple(i/10 for i in range(-9, 10))


def contrast(direction, mode):
    energy = direction.float().square().mean(1, keepdim=True)
    flat = energy.flatten(2)
    mean = flat.mean(-1, keepdim=True)
    relative = (flat - mean) / (flat + mean).clamp_min(1e-20)
    z = (relative - relative.mean(-1, keepdim=True)) * .5
    if mode == "shifted":
        z = z.roll(z.shape[-1] // 2, dims=-1)
    elif mode != "aligned":
        raise ValueError(f"Unknown field alignment {mode}")
    return z.reshape_as(energy)


def coefficients(sums, slopes):
    xx, xz, zz, xy, zy = sums
    if xx <= 0 or not all(math.isfinite(v) for v in sums):
        raise ValueError("Generated edit has no training energy")
    choices = []
    for slope in slopes:
        dot = xy + slope*zy
        norm = xx + 2*slope*xz + slope*slope*zz
        if norm <= 0:
            raise ValueError("Candidate gain has no energy")
        amplitude = max(.25, min(4., dot/norm))
        error = amplitude*amplitude*norm - 2*amplitude*dot
        choices.append((error, abs(slope), slope, amplitude))
    error, _, slope, amplitude = min(choices)
    return dict(amplitude=amplitude, slope=slope, train_error_minus_teacher_energy=error)


def training_stats(rt, adapter, cache):
    totals = {mode: torch.zeros(5, dtype=torch.float64, device=rt.device) for mode in ("aligned","shifted")}
    observed = 0
    for pos,t in enumerate(rt.teacher_times):
        records = [cache[i*20+j+pos] for i in range(16) for j in (0,10)]
        if any(r["timestep"] != t for r in records):
            raise ValueError("Mismatched teacher timestep")
        x,c,target,neutral = (torch.cat([r[k] for r in records]).to(rt.device)
                              for k in ("latent","embedding","positive","neutral"))
        base, direction = native_fields(rt, adapter, x,t,c,1.)
        with rt.mixer.scales({VARIATION:1.}):
            torch.testing.assert_close((base+direction).to(rt.dtype).float(),rt.predict(x,t,c),rtol=0,atol=0)
        delta = target.double() - neutral.double()
        g = direction.double()
        for mode,total in totals.items():
            gz = g * contrast(direction,mode).double()
            total += torch.stack((g.square().sum(),(g*gz).sum(),gz.square().sum(),(g*delta).sum(),(gz*delta).sum()))
        observed += len(records)
    if observed != 320:
        raise ValueError("Incomplete teacher exposure")
    return {k:v.tolist() for k,v in totals.items()}


def native_fields(rt, adapter, x,t,c,dial):
    base = rt.predict(x,t,c)
    edit, gain = adapter.field_blend(c.float(),adapter.branches[0],adapter.particles)
    return base, gain*(rt.predict(x,t,c.float()+dial*edit) - base)


def evaluate(rt, adapter, panels, modes):
    scores = {}
    for mode in MODES:
        amplitude, slope = (modes[mode][k] for k in ("amplitude","slope"))
        result = {}
        def field(x,t,c,dial):
            base, direction = native_fields(rt, adapter, x,t,c,dial)
            multiplier = amplitude*(1+slope*contrast(direction,mode)) if slope else amplitude
            return (base+multiplier*direction).to(rt.dtype).float()

        for split, data, panel, reference in panels:
            endpoints = {}
            def score(d):
                for dial in (d/2,d):
                    if dial not in endpoints:
                        predict = lambda x,t,c: field(x,t,c,dial)
                        endpoints[dial] = trajectory(rt,data.x,data.tokens,predict=predict)[1]
                return pair_score(panel,reference,data.mask,endpoints[d/2],endpoints[d])["score"]
            if split == "calibration":
                curve = {strength:score(strength) for strength in DIALS}
                best = max(DIALS,key=lambda k:(curve[k],-k))
                result.update(dial=best,calibration=curve[best])
            else:
                result.update(score=score(result["dial"]),nominal=score(1.))
        scores[mode] = result
    return scores


@torch.inference_mode()
def replay(source, seed, effect, device, times):
    path = source/"development"/effect/"scalar-2x"/f"{seed}.json"
    receipt = checked_fit(path,seed,effect,"scalar-2x",times)
    if "score" not in receipt:
        return dict(status="diverged",receipt=receipt)
    rt = runtime(seed,device,trajectory_schedule="studio10")
    rt.identity = dict(rt.identity,protocol="multi-effect-v1")
    try:
        train,cal,held = (Scenes.make(seed+off,n,rt.device,effect) for off,n in ((10000,64),(20000,64),(30000,128)))
        scene_hash = hashlib.sha256()
        for data in (train,cal,held):
            for t in (data.x,data.tokens,data.mask,data.gate):
                scene_hash.update(t.cpu().numpy().tobytes())
        scale,*_ = train_scale(rt,train,effect)
        if rt.identity != receipt["model"] or scene_hash.hexdigest() != receipt["data"] or scale != read(path)["train_norm"]["scale"]:
            raise ValueError("Original model, inputs or teacher scale changed")
        with TemporaryDirectory() as temp:
            cache = make_cache(Path(temp),rt,train,seed,effect,scale)
            if cache.index["fingerprint"] != receipt["teacher"] or len(cache) != 320:
                raise ValueError("Exposed different training trajectories")
            raw = path.with_suffix(".weights")/"raw.safetensors"
            adapter = ParticleAdapter.for_export(rt.transformer,raw).to(rt.device)
            adapter.load_export(raw,model_identity=rt.identity)
            rt.mixer.add(VARIATION,adapter)
            with rt.mixer.scales({}):
                stats = training_stats(rt,adapter,cache)
        controls = {"original":dict(amplitude=1.,slope=0.),"constant":coefficients(stats["aligned"],(0.,))}
        fitted = {mode:coefficients(s,SLOPES) for mode,s in stats.items()}
        params = {**controls,**fitted}
        panels = []
        for split,data in (("calibration",cal),("held",held)):
            panel = data.panel(rt,scale)
            panels.append((split,data,panel,references(rt,data,scale,panel)))
        with rt.mixer.scales({}):
            scores = evaluate(rt,adapter,panels,params)
        original = scores["original"]
        if (original["dial"] != receipt["selected_dial"] or abs(original["score"]-receipt["score"]) > 1e-6
                or abs(original["nominal"]-receipt["unit_score"]) > 1e-6):
            raise ValueError("Unit field multiplier failed exact replay of the archived score")
        return dict(status="measured",receipt=receipt,stats=stats,parameters=params,scores=scores)
    finally:
        rt.mixer.close()


def summarize(rows):
    if any(v["status"] != "measured" for seed in rows.values() for v in seed.values()):
        return dict(complete=False,advance=False)
    scores = {}
    for mode in MODES:
        effects = {e:fmean(c[e]["scores"][mode]["score"] for c in rows.values()) for e in EFFECTS}
        seeds = {s:fmean(c["scores"][mode]["score"] for c in cells.values()) for s,cells in rows.items()}
        nominal = fmean(c["scores"][mode]["nominal"] for cells in rows.values() for c in cells.values())
        scores[mode] = dict(mean=fmean(seeds.values()),nominal=nominal,effects=effects,seeds=seeds)
    candidate = scores["aligned"]
    wins = {m:sum(v > scores[m]["seeds"][s] for s,v in candidate["seeds"].items()) for m in ("original","constant","shifted")}
    advance = (all(candidate["mean"] >= scores[m]["mean"]+1 and wins[m]>=2 for m in wins)
               and candidate["effects"]["quadrant"] >= scores["shifted"]["effects"]["quadrant"]+1
               and candidate["nominal"] >= scores["original"]["nominal"]-1)
    return dict(complete=True,scores=scores,paired_wins=wins,advance=advance)


def main(root, source, device):
    root.mkdir(exist_ok=True,parents=True)
    protocol = dict(seeds=list(DEV),effects=list(EFFECTS),slopes=list(SLOPES),arms=list(MODES),
                    question="Can the frozen network's own change under the learned caption supply a portable cue to adjust the edit at individual sites? Use only response magnitudes at inference. Compare with a spatially displaced version of exactly the same cue.",
                    training="Frozen adversarial RAWs. Use the original 320 exposed training rows per fit to estimate a bounded constant amplitude and one scalar slope by least squares. The feature is the centered relative energy of the predicted edit within each example. It accepts any spatial field size. No annotations, teacher fields, custom model hooks or coordinates enter prediction. Calibrate the user dial separately per mode on the calibration split.",
                    gate="Advance to an adversarial experiment only with at least +1 held-out point and two of three backbone wins against each of the original, constant and shifted controls, +1 localized point over shifted, and nominal score within one point of the original. The fitted readouts are diagnostics.",
                    source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"time_gain_headroom.py",HERE/"toy.py",HERE/"effect_trials.py",HERE/"located_score.py")})
    if (root/"protocol.json").exists() and read(root/"protocol.json") != protocol:
        raise ValueError("Generated-field diagnostic changed")
    save(root/"protocol.json",protocol)
    times = read(source/"pilot.json")["teacher_timesteps"]
    rows = {}
    for seed in DEV:
        cells = {}
        for effect in EFFECTS:
            path = root/f"{seed}-{effect}.json"
            if not path.is_file():
                save(path,replay(source,seed,effect,device,times))
            cells[effect] = read(path)
        rows[str(seed)] = cells
    save(root/"evidence.json",rows)
    save(root/"decision.json",summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("source",type=Path)
    parser.add_argument("--device",default="cuda:0")
    args = parser.parse_args()
    main(args.root,args.source,args.device)

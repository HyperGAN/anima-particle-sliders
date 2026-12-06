"""Screen a single native forward with the same learnable scalar and caption displacement."""
import argparse
import fcntl
from pathlib import Path
from statistics import fmean

import torch
from effect_trials import EFFECTS, FOLDED_GAIN
from located_score import PROTOCOL
from located_screen import digest
from lumen_studio.particles import ParticleAdapter
from mask_free_noise_screen import DEV
from portable_critic_screen import FULL, check_pair, phase, receipt, summarize
from reachability_screen import HERE, PRODUCT, read, save
from scalar_gain_screen import BASE, SCALAR_GAIN
from toy import COSMOS, UNET, VARIATION, runtime, scenes

ARMS = (FOLDED_GAIN, SCALAR_GAIN, FULL, BASE)
FRESH = (85103, 85313, 85531, 85717, 85909)


def compare_initial(cells):
    check_pair(cells)
    if all("score" in cells[a] for a in (SCALAR_GAIN, FOLDED_GAIN)):
        left, right = (cells[a] for a in (SCALAR_GAIN, FOLDED_GAIN))
        for field in ("generator_parameters", "critic_parameters", "initial_state", "sigma"):
            if left[field] != right[field]:
                raise ValueError("Different initial model, buffers or noise: " + field)
        if left["initial_state"]["spatial_mask"]:
            raise ValueError("Unexpected map in the single-scalar comparison")


@torch.no_grad()
def forward_counts(paths, family):
    pairs = {a:receipt(p,75131,"constant",a,steps=1) for a,p in paths.items()}
    compare_initial(pairs)
    counts = {}
    for arm, path in paths.items():
        rt = runtime(75131,"cpu",family)
        rt.identity = dict(rt.identity,protocol="multi-effect-v1")
        try:
            if pairs[arm]["model"] != rt.identity:
                raise ValueError("Incorrect preflight backbone")
            raw = path.with_suffix(".weights") / "raw.safetensors"
            model = ParticleAdapter.for_export(rt.transformer,raw)
            model.load_export(raw,model_identity=rt.identity)
            rt.mixer.add(VARIATION,model)
            x, caption, _, _ = scenes(97881,3,rt.device)
            edit,gain = model.field_blend(caption,model.branches[0],model.particles)
            with rt.mixer.scales({}):
                off = rt.predict(x,650.,caption)
                folded = rt.predict(x,650.,caption+(2.*gain)*edit)
            calls = []
            with rt.transformer.register_forward_pre_hook(lambda m, args: calls.append(1)):
                with rt.mixer.scales({VARIATION:0.}):
                    assert torch.equal(rt.predict(x,650.,caption),off)
                off_calls = len(calls)
                calls.clear()
                with rt.mixer.scales({VARIATION:2.}):
                    actual = rt.predict(x,650.,caption)
            expected = 1 if arm == FOLDED_GAIN else 2
            if off_calls != 1 or len(calls) != expected or (arm == FOLDED_GAIN and not torch.equal(folded,actual)):
                raise ValueError("Incorrect native output or number of frozen forwards")
            counts[arm] = dict(off=off_calls, on=len(calls), raw=pairs[arm]["raw"])
        finally:
            rt.mixer.close()
    return counts


def stage(folder, seeds, sources):
    rows = phase(folder,seeds,sources,arms=ARMS,workers=2)
    for effects in rows.values():
        for cells in effects.values():
            compare_initial(cells)
    return rows,summarize(rows,ARMS)


def advances(summary,wins,margin):
    means = summary["means"]
    if any(m is None for m in means.values()):
        return False
    for arm in (SCALAR_GAIN,FULL,BASE):
        allowance = 0. if arm == BASE else margin
        if means[FOLDED_GAIN] + allowance <= means[arm]:
            return False
        if sum(r[FOLDED_GAIN] + allowance > r[arm] for r in summary["by_seed"].values()) < wins:
            return False
    return True


def preflight_rule(probe, scalar):
    effects = {}
    for effect in EFFECTS:
        diffs = []
        for s in DEV[:2]:
            row = read(probe / f"{s}-{effect}.json")
            src = receipt(scalar / effect / SCALAR_GAIN / f"{s}.json", s, effect, SCALAR_GAIN)
            if row["raw"] != src["raw"] or row["data"] != src["data"] or abs(row["intact"]["score"] - src["score"]) > 1e-6:
                raise ValueError("Frozen replay differs from registered scalar fit")
            diffs.append(row["recalibrated"]["score"] - row["intact"]["score"])
        effects[effect] = diffs
    return effects, fmean(fmean(v) for v in effects.values()) >= -1. or any(min(effects[e])>=2. for e in ("constant","context"))


def main(folder, probe, pilot, scalar_pilot, unet_pilot, scalar, full, base):
    folder.mkdir(exist_ok=True,parents=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        diffs, allowed = preflight_rule(probe,scalar)
        if not allowed or read(probe / "protocol.json")["source"] != digest(HERE / "single_pass_probe.py"):
            raise ValueError("Prior replay did not clear the registered screening rule")
        checked = {family:forward_counts({FOLDED_GAIN:pilot/(label+".json"), SCALAR_GAIN:control/(SCALAR_GAIN+".json")},family)
                   for family,label,control in ((COSMOS,"cosmos",scalar_pilot),(UNET,"unet",unet_pilot))}
        protocol = dict(metric=PROTOCOL, updates=448, batch=2, development=list(DEV),fresh=list(FRESH),arms=list(ARMS),
                        frozen_gain_differences=diffs, replay_protocol=digest(probe / "protocol.json"), preflight=checked,
                        screen="Advance if the one-forward model beats the product base and stays within a point of both caption controls on average and on two of three backbones.",
                        qualification="95 mean and four of five wins with no margin versus each control.",
                        source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"effect_trials.py",
                                HERE/"portable_critic_screen.py",HERE/"located_score.py",PRODUCT/"lumen_studio/particles.py",
                                PRODUCT/"lumen_studio_scoped/training.py")})
        if (folder/"protocol.json").is_file() and read(folder/"protocol.json") != protocol:
            raise ValueError("Registered folded-gain comparison changed")
        save(folder/"protocol.json",protocol)
        if (folder/"decision.json").is_file():
            return
        dev, summary = stage(folder,DEV,{SCALAR_GAIN:scalar,FULL:full,BASE:base})
        save(folder/"development-evidence.json",dev)
        result = dict(screen=summary, advanced=advances(summary,2,1.), solved=False)
        save(folder/"screen.json",result)
        if result["advanced"]:
            fresh,final = stage(folder/"confirmation", FRESH,{})
            save(folder/"confirmation-evidence.json",fresh)
            result.update(confirmation=final,solved=advances(final,4,0.) and final["means"][FOLDED_GAIN] >= 95.)
        save(folder/"decision.json",result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","probe","pilot","scalar_pilot","unet_pilot","scalar","full","base"):
        parser.add_argument(name,type=Path)
    main(**{k:v.resolve() for k,v in vars(parser.parse_args()).items()})

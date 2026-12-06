"""Reconstruct the located score of frozen milestones after a fixed-horizon fit has ended."""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch

from effect_trials import Scenes, response_diagnostics, train_scale
from located_score import measure, references
from located_screen import digest
from lumen_studio.particles import ParticleAdapter
from native_milestones import Milestones
from reachability_screen import read, save
from shared_displacement_probe import mask_swap
from toy import GAINS, VARIATION, runtime


@torch.no_grad()
def replay(path, device):
    fit = read(path)
    directory = path.with_suffix(".milestones")
    identity = read(directory / "identity.json")
    ticks = identity.pop("ticks")
    history = Milestones(path, ticks, **identity)
    last, _ = history.latest()
    if last is None or Path(last.path).parent.name != str(fit["steps"]):
        raise ValueError("Historical scoring requires a verified terminal checkpoint")
    seed, effect = fit["seed"], fit["effect"]
    if (identity["recipe"], identity["seed"], identity["effect"], identity["horizon"]) != (
        fit["recipe"], seed, effect, fit["steps"]
    ):
        raise ValueError("Terminal fit and milestone identities differ")
    rt = runtime(seed, device)
    rt.identity = dict(rt.identity, protocol="multi-effect-v1")
    try:
        train, cal, held = (Scenes.make(seed + offset, count, rt.device, effect)
                            for offset, count in ((10000, 64), (20000, 64), (30000, 128)))
        data = hashlib.sha256()
        for split in (train, cal, held):
            for tensor in (split.x, split.tokens, split.mask, split.gate):
                data.update(tensor.cpu().numpy().tobytes())
        if data.hexdigest() != fit["data_sha256"]:
            raise ValueError("Reconstructed scenes differ from the terminal fit")
        scale, _, _ = train_scale(rt, train, effect)
        cal_panel, held_panel = cal.panel(rt, scale), held.panel(rt, scale)
        cal_refs = references(rt, cal, scale, cal_panel)
        held_refs = references(rt, held, scale, held_panel)
        adapter = ParticleAdapter.for_export(rt.transformer, directory / str(ticks[0]) / "raw.safetensors").to(rt.device)
        rt.mixer.add(VARIATION, adapter)
        rows = {}
        for tick in ticks:
            snapshot = directory / str(tick)
            receipt = read(snapshot / "receipt.json")
            if (read(snapshot / "raw.engine.json")["completed_steps"] != tick
                or receipt["schedule_horizon"] != fit["schedule_horizon"]
                or receipt["metrics"]["g_row_exposures"] != tick * fit["coordinate_gate"]["batch"]):
                raise ValueError("Wrong training exposure at frozen checkpoint")
            adapter.load_export(str(snapshot / "raw.safetensors"), model_identity=rt.identity)
            predictions = {}
            curve = [measure(rt, cal_panel, cal_refs, cal.mask, gain, predictions)
                     for gain in (*GAINS, 6., 7., 8., 9., 10.)]
            dial = max(curve, key=lambda v: (v["score"], -v["strength"]))["strength"]
            held_predictions = {}
            selected = measure(rt, held_panel, held_refs, held.mask, dial, held_predictions)
            row = dict(selected=selected, diagnostics=response_diagnostics(
                held_panel[3], held_panel[5], held_predictions[dial], held.mask),
                raw_sha256=receipt["hashes"]["raw.safetensors"], receipt_sha256=digest(snapshot / "receipt.json"),
                elapsed_seconds=receipt["elapsed_seconds"], calibration=curve)
            if effect == "quadrant":
                row["mask_swap"] = mask_swap(rt, held, held_panel, held_refs, SimpleNamespace(adapter=adapter), selected, seed)
            rows[tick] = row
        terminal = rows[ticks[-1]]
        comparisons = [(terminal["selected"]["strength"], fit["selected"]["strength"]),
                       (terminal["selected"]["score"], fit["score"]),
                       (terminal["diagnostics"]["output_energy_in_region"],
                        fit["diagnostics"]["selected"]["output_energy_in_region"])]
        if effect == "quadrant":
            comparisons.append((terminal["mask_swap"]["drop"], fit["mask_swap"]["drop"]))
        if any(abs(actual - expected) > 1e-5 for actual, expected in comparisons):
            raise ValueError(f"Terminal RAW replay differs from archived native fit {comparisons}")
        save(directory / "evaluation.json", dict(identity=history.identity, data_sha256=data.hexdigest(),
             terminal_receipt=digest(path), milestones=rows))
    finally:
        rt.mixer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    replay(args.fit, args.device)

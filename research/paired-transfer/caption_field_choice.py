"""Compare two explanations of the *training* velocity edits on withheld whole scenes."""
import math

import torch

from field_predictability import choose

DELTA = .25
POSITIONS = (2, 7)
RIDGE = .0001


def caption_basis(runtime, row):
    """Measure central finite differences of the frozen predictor at the unedited caption."""
    caption = row["embedding"].to(runtime.device, torch.float32)
    if caption.shape != (1, 4, 16):
        raise ValueError("This toy estimates all 64 shared caption coordinates")
    directions = torch.eye(caption.numel(), device=caption.device).reshape(-1, *caption.shape[1:])
    probes = torch.cat((caption + DELTA * directions, caption - DELTA * directions))
    latent = row["latent"].to(runtime.device)
    outputs = [runtime.predict(latent.expand(len(p), *latent.shape[1:]), row["timestep"], p).flatten(1)
               for p in probes.split(32)]
    plus, minus = torch.cat(outputs).double().chunk(2)
    return ((plus - minus) / (2 * DELTA)).T.cpu()


def sufficient_stats(x, y):
    return x.T @ x, x.T @ y, y.square().sum()


def fold_error(training, held):
    gram, cross, _ = training
    scale = gram.diag().mean()
    if scale <= 0 or not torch.isfinite(scale):
        raise ValueError("Degenerate predictor design")
    ridge = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device) * (RIDGE * scale)
    beta = torch.linalg.solve(gram + ridge, cross)
    g, c, energy = held
    error = float(energy - 2 * (beta * c).sum() + (beta * (g @ beta)).sum())
    if not math.isfinite(error) or error < -1.e-8 * float(energy) or float(energy) <= 0:
        raise ValueError("Invalid held-out prediction error or target energy")
    return max(0., error)


@torch.inference_mode()
def choose_against_caption(model, cache):
    reference = choose(cache)
    folds = [{}, {}]
    selected = 0
    offset = 0
    for scene, shard in enumerate(cache.index["shards"]):
        fold = folds[(scene // 4) % 2]
        used = set()
        for i in range(shard["count"]):
            row = cache[offset + i]
            if row["position"] not in POSITIONS:
                continue
            key = (row["trajectory"], row["position"])
            if key in used:
                raise ValueError("Duplicate trajectory sample in this scene")
            used.add(key)
            y = (row["positive"].double() - row["neutral"].double()).reshape(-1, 1)
            basis = caption_basis(model, row)
            neutral = row["neutral"].double()
            channels = neutral.shape[1]
            features = neutral.movedim(1, -1).reshape(-1, channels)
            features = torch.cat((features, torch.ones_like(features[:, :1])), dim=1)
            target = y.reshape_as(neutral).movedim(1, -1).reshape(-1, channels)
            for name, x, target_values in (("caption", basis, y), ("field", features, target)):
                parts = sufficient_stats(x, target_values)
                if name in fold:
                    for total, part in zip(fold[name], parts, strict=True):
                        total.add_(part)
                else:
                    fold[name] = parts
            selected += 1
        if used != {(path, pos) for path in ("neutral", "positive") for pos in POSITIONS}:
            raise ValueError("Wrong timestep or trajectory coverage")
        offset += shard["count"]
    energies = [float(f["field"][2]) for f in folds]
    if any(not math.isclose(float(f["caption"][2]), e, rel_tol=1.e-10) for f, e in zip(folds, energies)):
        raise ValueError("The candidate probes saw different targets")
    errors = {k: [fold_error(folds[1-i][k], folds[i][k]) for i in (0, 1)] for k in ("field", "caption")}
    explained = {k: 1 - math.fsum(v) / math.fsum(energies) for k, v in errors.items()}
    return dict(role="neutral-field-affine" if explained["field"] > explained["caption"] else "scalar-2x",
                explained=explained, withheld_error=errors, withheld_energy=energies, original_rule=reference,
                teacher=reference["teacher"], inputs=reference["inputs"], total_training_rows=offset,
                compared_rows=selected, folds=reference["folds"], absolute_probe_step=DELTA,
                positions=list(POSITIONS), relative_ridge=RIDGE)

"""Anima block-union fitting on native diffusion trajectories."""
from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from safetensors.torch import save_file

from .contracts import canonical
from .particles import ARCHITECTURE, JOINT2_FORMAT, V2_ARCHITECTURE, V2_FORMAT, Branch, WinnerBranch
from .checkpoint_validation import validated_tensor_state

FORMAT = "anima-turbo-routed-particle-union-v3"
V2_UNION_FORMAT = "anima-turbo-routed-particle-union-v4"


class MergedAdapter(nn.Module):
    def __init__(self, names, particles, branches):
        super().__init__()
        self.names = names
        self.register_buffer("particles", particles)
        self.branches = nn.ModuleList(branches)


def from_state(state, meta):
    from particle_slider_merging import Budget, CompactBlock, CompactBranch
    arch = V2_ARCHITECTURE if meta["format"] == V2_UNION_FORMAT else ARCHITECTURE
    rank = arch["rank"]
    n = meta["blocks"]
    budget = Budget.for_count(n, meta["profile"])
    if meta["architecture"] != arch or meta["alpha"] not in (0.5, 0.75, 1., 1.25, 1.5):
        raise ValueError("Invalid Anima union architecture or alpha")
    branches = []
    for i in range(len(meta["targets"])):
        prefix = f"branches.{i}."
        inputs = state[prefix + "blocks.0.down.weight"].shape[1]
        outputs, k = state[prefix + "up.weight"].shape
        if max(inputs, outputs) > 8192 or k != min(budget.up, outputs, rank*n):
            raise ValueError("Invalid union dimensions")
        branch_type = WinnerBranch if arch == V2_ARCHITECTURE else Branch
        router = branch_type(rank, rank).routed.router
        blocks = [CompactBlock(inputs, rank, 4, deepcopy(router), budget) for _ in range(n)]
        branches.append(CompactBranch(blocks, outputs, rank, k))
    net = MergedAdapter(meta["targets"], torch.empty(budget.particles, 4), branches)
    if any(v.dtype != torch.float16 for v in state.values()):
        raise ValueError("Expected FP16 union storage")
    net.load_state_dict(validated_tensor_state({k: v.float() for k, v in state.items()}, net.state_dict()))
    return net.requires_grad_(False).eval()


@torch.no_grad()
def collect(runtime, names, adapters, strengths, prompt, seed, width, height, rows):
    """Keep only native down-projections. The full transformer activations never leave the device."""
    from contextlib import ExitStack
    from .model_profiles import sampling
    trajectory_steps = sampling(runtime).steps
    saved = [[] for _ in names]
    modules = dict(runtime.transformer.named_modules())
    with ExitStack() as stack:
        for i, name in enumerate(names):
            def capture(_module, args, i=i):
                if runtime.mixer.strengths != strengths:
                    # A guided runtime runs its negative pass with the rack
                    # muted (mixer.scales({})). Those inputs never carry the
                    # rack's effect, so they are not calibration trajectory.
                    return
                x = args[0].reshape(-1, args[0].shape[-1])
                step = len(saved[i])
                count = (step + 1) * rows // trajectory_steps - step * rows // trajectory_steps
                # Short cross-attention sequences repeat across steps. Preserve their
                # empirical token distribution, without allocating model-width probes.
                index = torch.arange(count, device=x.device) * len(x) // count
                x = x[index].float()
                saved[i].append(torch.stack([a.branches[i].down(x) for a in adapters]).cpu())
            stack.callback(modules[name].register_forward_pre_hook(capture).remove)
        with runtime.mixer.scales(strengths):
            image = runtime.render(prompt, seed, width=width, height=height, steps=trajectory_steps)
    if any(len(captured) != trajectory_steps for captured in saved):
        raise ValueError("Incomplete Anima calibration trajectory")
    return [torch.cat(captured, dim=1) for captured in saved], image


@torch.no_grad()
def check_export(runtime, exported, sources, scales, strengths, prompt, seed, width, height):
    """Score the serialized branches on a third, untouched native trajectory."""
    from contextlib import ExitStack
    from particle_slider_merging import retention
    from .model_profiles import sampling
    totals = torch.zeros(1 + len(sources), 3, device=runtime.device, dtype=torch.float64)
    modules = dict(runtime.transformer.named_modules())
    with ExitStack() as stack:
        for index, name in enumerate(exported.names):
            def observe(_module, args, i=index):
                if runtime.mixer.strengths != strengths:
                    # Skip the guided runtime's muted negative pass, as in collect.
                    return
                rows = args[0].reshape(-1, args[0].shape[-1])
                x = rows[::max(1, len(rows) // 64)][:64].float()
                branch = exported.branches[i]
                preds, refs = [], []
                for j, (source, scale, block) in enumerate(zip(sources, scales, branch.blocks)):
                    src = source.branches[i]
                    truth = src.up(src.routed(src.down(x), source.particles)) * scale
                    features = block(x, exported.particles)
                    rank = features.shape[-1]
                    part = branch.reduce.weight[:, j*rank:(j+1)*rank]
                    preds.append(branch.up(features @ part.T))
                    refs.append(truth)
                for j, (a, b) in enumerate(zip([branch(x, exported.particles), *preds], [sum(refs), *refs])):
                    totals[j] += torch.stack((a.square().sum(), (a*b).sum(), b.square().sum())).double()
            stack.callback(modules[name].register_forward_pre_hook(observe).remove)
        with runtime.mixer.scales(strengths):
            runtime.render(prompt, seed, width=width, height=height, steps=sampling(runtime).steps)
    return retention(totals.cpu(), 1.).tolist()


def expand_hidden(net, rank):
    """Pad a previously pruned feature net to native width without changing its function."""
    from particle_sliders.reference import mlp
    wide = mlp(net[0].in_features, rank, ARCHITECTURE["branch_width"]).to(net[0].weight)
    with torch.no_grad():
        for old, new in zip(net[::2], wide[::2], strict=True):
            new.weight.zero_()
            new.bias.zero_()
            new.weight[:old.out_features, :old.in_features].copy_(old.weight)
            new.bias[:old.out_features].copy_(old.bias)
    return wide.requires_grad_(False)


@torch.no_grad()
def pad_branch(branch, rank):
    """Embed a legacy routed branch in rank-16 coordinates for the shared solver."""
    # Its teacher is still the original signed rack. Copy its old rank coordinates
    # and leave the extra coordinates identically zero.
    old = branch.down.out_features
    def pad_input(layer, extra_at):
        padded = nn.Linear(layer.in_features + rank - old, layer.out_features).to(layer.weight)
        padded.weight.zero_()
        padded.weight[:, :extra_at].copy_(layer.weight[:, :extra_at])
        padded.weight[:, extra_at + rank - old:].copy_(layer.weight[:, extra_at:])
        padded.bias.copy_(layer.bias)
        return padded

    result = deepcopy(branch)
    result.down = nn.Linear(branch.down.in_features, rank, bias=False).to(branch.down.weight)
    result.down.weight.zero_()
    result.down.weight[:old].copy_(branch.down.weight)
    result.up = nn.Linear(rank, branch.up.out_features, bias=False).to(branch.up.weight)
    result.up.weight.zero_()
    result.up.weight[:, :old].copy_(branch.up.weight)
    result.routed.router[0] = pad_input(branch.routed.router[0], old)
    result.routed.net[0] = pad_input(branch.routed.net[0], old)
    end = branch.routed.net[-1]
    result.routed.net[-1] = nn.Linear(end.in_features, rank).to(end.weight)
    result.routed.net[-1].weight.zero_()
    result.routed.net[-1].bias.zero_()
    result.routed.net[-1].weight[:old].copy_(end.weight)
    result.routed.net[-1].bias[:old].copy_(end.bias)
    return result.eval().requires_grad_(False)


def apply_merge_alpha(packed, alpha):
    """Scale the serialized projection factors at their actual storage precision."""
    scaled = dict(packed)
    if alpha != 1.0:
        for name, value in packed.items():
            if name.endswith(".up.weight"):
                scaled[name] = (value.float() * alpha).half()
                if not scaled[name].isfinite().all():
                    raise OverflowError("Merge alpha exceeds the FP16 storage range")
    return scaled


def fit(runtime, strengths, prompt, seed, width, height, output, progress):
    from particle_slider_merging import Budget, attention_mass, fit_branch, retention, weighted_centers
    from .merge_alpha import search_merge_alpha
    keys = list(strengths)
    adapters, scales = [], []
    for key in keys:
        source = runtime.mixer.adapters[key]
        if isinstance(source, MergedAdapter):
            # Convert the already fitted factors to ordinary routed blocks for
            # the new teacher. No original checkpoint files are needed.
            for j in range(len(source.branches[0].blocks)):
                branches = []
                for merged in source.branches:
                    part = merged.blocks[j]
                    rank = part.expand.out_features
                    branch_type = WinnerBranch if rank == V2_ARCHITECTURE["rank"] else Branch
                    native = branch_type(part.down.in_features, merged.up.out_features).to(runtime.device)
                    with torch.no_grad():
                        native.down.weight.copy_(part.expand.weight @ part.down.weight)
                        native.up.weight.copy_(merged.up.weight @ merged.reduce.weight[:, j*rank:(j+1)*rank])
                    native.routed.router = part.router
                    native.routed.net = expand_hidden(part.net, rank)
                    branches.append(native.requires_grad_(False))
                adapters.append(MergedAdapter(source.names, source.particles, branches))
                scales.append(strengths[key])
        else:
            adapters.append(source)
            scales.append(strengths[key] * getattr(source, "source_gain", 1.))
    names = adapters[0].names
    if not names or any(a.names != names for a in adapters):
        raise ValueError("Anima unions require matching native attention projections")
    rank = max(a.branches[0].down.out_features for a in adapters)
    for index, adapter in enumerate(adapters):
        if adapter.branches[0].down.out_features < rank:
            adapters[index] = MergedAdapter(names, adapter.particles,
                                             [pad_branch(branch, rank) for branch in adapter.branches])
    Budget.for_count(len(adapters))
    clouds = [a.particles.detach() for a in adapters]
    progress(1, "Collecting activation probes from the slider rack")
    train, teacher = collect(runtime, names, adapters, strengths, prompt, seed, width, height, 8192)
    progress(2, "Checking the rack on a second seed")
    held, _ = collect(runtime, names, adapters, strengths, prompt, seed ^ 1, width, height, 1024)
    device = runtime.device
    masses = [torch.zeros(len(c), device=device) for c in clouds]
    with torch.no_grad():
        for i, projections in enumerate(train):
            for j, (source, cloud) in enumerate(zip(adapters, clouds)):
                masses[j] += attention_mass(source.branches[i], projections[j, ::8].to(device), cloud)
    for profile, start in (("compact", 3), ("gentle", 115)):
        budget = Budget.for_count(len(adapters), profile)
        book = weighted_centers(torch.cat(clouds), torch.cat(masses), budget.particles)
        branches, ensemble, contributions = [], [], []
        for i in range(len(names)):
            if i % 8 == 0:
                progress(start + i // 2, f"Fitting {profile} merge · projection {i + 1} of {len(names)}")
            branch, total, parts = fit_branch(
                [a.branches[i] for a in adapters], clouds, scales, book,
                train[i].to(device), held[i].to(device), budget)
            branches.append(branch.cpu())
            ensemble.append(total)
            contributions.append(torch.stack(parts))
        union = torch.stack(ensemble).sum(0)
        block = torch.stack(contributions).sum(0)
        sweep = {alpha: float(retention(union, alpha)) for alpha in (0.5, 0.75, 1., 1.25, 1.5)}
        alpha = max(sweep, key=sweep.get)
        scores = dict(ensemble_retention=sweep[alpha], block_retention=retention(block, alpha).tolist(),
                      alpha=alpha, alpha_sweep=sweep, projections=len(names), fit_rows=8192,
                      validation_rows=1024, calibration_seed=seed, validation_seed=seed ^ 1)
        if scores["ensemble_retention"] >= .95 and min(scores["block_retention"]) >= .90:
            break
    if min(scores["ensemble_retention"], *scores["block_retention"]) <= 0:
        raise ValueError("This merge lost a source contribution on the check seed. Adjust the mix and try again.")
    scores["profile"] = profile
    net = MergedAdapter(names, book.cpu(), branches)
    with torch.no_grad():
        for branch in branches:
            branch.up.weight.mul_(alpha)
    winner = rank == V2_ARCHITECTURE["rank"]
    metadata = dict(format=V2_UNION_FORMAT if winner else FORMAT,
                    architecture=V2_ARCHITECTURE if winner else ARCHITECTURE, targets=names,
                    model_identity=runtime.identity, blocks=len(adapters), alpha=alpha, profile=profile,
                    merge_scores=scores, source_strengths=scales)
    packed = {k: v.half().contiguous() for k, v in net.state_dict().items()}
    if any(not v.isfinite().all() for v in packed.values()):
        raise ValueError("The fitted adapter exceeds the FP16 storage range")
    output = Path(output)
    with TemporaryDirectory(dir=output.parent) as scratch:
        candidate = Path(scratch) / "union.safetensors"
        save_file(packed, str(candidate), metadata={"anima": canonical(metadata)})
        progress(226, "Checking saved weights on a fresh seed")
        exported = load_for_runtime(runtime, candidate)
        test_seed = seed ^ 2
        score = check_export(runtime, exported, adapters, scales, strengths, prompt, test_seed, width, height)
        if min(score) <= 0 or not all(math.isfinite(value) for value in score):
            raise ValueError("Saved weights lost a source contribution on the fresh-seed check")
        scores.update(check_seed=test_seed, ensemble_retention=score[0], block_retention=score[1:],
                      validation_ensemble_retention=sweep[alpha])
        # Search takes place after freezing and loading the fitted adapter. Each trial
        # plays the same quantized factors that its export would use at strength one.
        mixer = runtime.mixer
        key = "__merge_alpha"
        while key in mixer.adapters:
            key += "_"

        def set_alpha(gain):
            state = apply_merge_alpha(packed, gain)
            with torch.no_grad():
                for index, branch in enumerate(exported.branches):
                    branch.up.weight.copy_(state[f"branches.{index}.up.weight"])
            return {key: 1.0}

        mixer.add(key, exported)
        try:
            calibration = search_merge_alpha(runtime, candidate, strengths, set_alpha, prompt, seed,
                                             width, height, progress)
        finally:
            mixer.adapters.pop(key)
            mixer.strengths.pop(key, None)
        merge_alpha = calibration["applied_alpha"]
        packed = apply_merge_alpha(packed, merge_alpha)
        scores.update(retention_scope="before_merge_alpha", merge_alpha=merge_alpha,
                      merge_alpha_search=calibration)
        metadata["merge_alpha"] = merge_alpha
        progress(237, "Saving the merge checkpoint")
        save_file(packed, str(candidate), metadata={"anima": canonical(metadata)})
        candidate.replace(output)
    return scores, teacher


def rack_identity_accepted(metadata, current):
    from .provenance import ROOT, before_hypergan, checkpoint_identity_accepted

    source = metadata["model_identity"]
    if checkpoint_identity_accepted(source, current):
        return True
    # Preserve the original format-specific replay certificates unchanged.
    previous = before_hypergan(current)
    for name in ("rack-inference-profiles.json", "rack-inference-0.17.json", "rack-inference-joint2.json"):
        profiles = json.loads((ROOT / "configs/anima" / name).read_text())["profiles"]
        if any(row["source"] == source and row["current"] in (current, previous) and row["format"] == metadata["format"]
               for row in profiles):
            return True
    return False


def load_for_runtime(runtime, path):
    from particle_io import ParticleNetwork
    from safetensors import safe_open
    from .response_noise import FORMAT as field_format, SCALAR_FORMAT
    with safe_open(str(path), framework="pt", device="cpu") as f:
        header = f.metadata() or {}
        native = json.loads(header.get("anima", "{}"))
    if "particle_slider_union" in header:
        from .exact_merge import load_exact
        adapter, _ = load_exact(path, lambda source: (load_for_runtime(runtime, source), runtime.identity))
        return adapter
    if native.get("format") in (field_format, SCALAR_FORMAT, JOINT2_FORMAT):
        # Formats the routed ParticleNetwork cannot rebuild load through their
        # own product adapter, e.g. the joint2 shared-net generator.
        from .particles import ParticleAdapter
        adapter = ParticleAdapter.for_export(runtime.transformer, path)
        adapter.load_export(path, model_identity=runtime.identity)
        return adapter.to(runtime.device)
    adapter, metadata = ParticleNetwork.load(path)
    if not rack_identity_accepted(metadata, runtime.identity):
        raise ValueError("The adapter belongs to a different Anima runtime")
    modules = dict(runtime.transformer.named_modules())
    for name, branch in zip(adapter.names, adapter.branches, strict=True):
        down = branch.blocks[0].down if hasattr(branch, "blocks") else branch.down
        if tuple(modules[name].weight.shape) != (branch.up.out_features, down.in_features):
            raise ValueError("Adapter projection dimensions differ from the transformer")
    if metadata["format"] == V2_FORMAT:
        adapter.source_gain = V2_ARCHITECTURE["alpha"] / V2_ARCHITECTURE["rank"]
    elif "network_alpha" in metadata:
        adapter.source_gain = metadata["network_alpha"] / ARCHITECTURE["rank"]
    return adapter.to(runtime.device)

"""Anima block-union fitting on native diffusion trajectories."""
from copy import deepcopy
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from safetensors.torch import save_file

from .contracts import canonical
from .particles import ARCHITECTURE
from .checkpoint_validation import validated_tensor_state

FORMAT = "anima-turbo-routed-particle-union-v3"


class MergedAdapter(nn.Module):
    def __init__(self, names, particles, branches):
        super().__init__()
        self.names = names
        self.register_buffer("particles", particles)
        self.branches = nn.ModuleList(branches)


def from_state(state, meta):
    from particle_slider_merging import Budget, CompactBlock, CompactBranch
    from .particles import Branch
    n = meta["blocks"]
    budget = Budget.for_count(n, meta["profile"])
    if meta["architecture"] != ARCHITECTURE or meta["alpha"] not in (0.5, 0.75, 1., 1.25, 1.5):
        raise ValueError("Invalid Anima union architecture or alpha")
    branches = []
    for i in range(len(meta["targets"])):
        prefix = f"branches.{i}."
        inputs = state[prefix + "blocks.0.down.weight"].shape[1]
        outputs, k = state[prefix + "up.weight"].shape
        if max(inputs, outputs) > 8192 or k != min(budget.up, outputs, 8*n):
            raise ValueError("Invalid union dimensions")
        router = Branch(8, 8).routed.router
        blocks = [CompactBlock(inputs, 8, 4, deepcopy(router), budget) for _ in range(n)]
        branches.append(CompactBranch(blocks, outputs, 8, k))
    net = MergedAdapter(meta["targets"], torch.empty(budget.particles, 4), branches)
    if any(v.dtype != torch.float16 for v in state.values()):
        raise ValueError("Expected FP16 union storage")
    net.load_state_dict(validated_tensor_state({k: v.float() for k, v in state.items()}, net.state_dict()))
    return net.requires_grad_(False).eval()


@torch.no_grad()
def collect(runtime, names, adapters, strengths, prompt, seed, width, height, rows):
    """Keep only native down-projections. The full transformer activations never leave the device."""
    from contextlib import ExitStack
    saved = [[] for _ in names]
    modules = dict(runtime.transformer.named_modules())
    with ExitStack() as stack:
        for i, name in enumerate(names):
            def capture(_module, args, i=i):
                x = args[0].reshape(-1, args[0].shape[-1])
                step = len(saved[i])
                count = (step + 1) * rows // 10 - step * rows // 10
                # Short cross-attention sequences repeat across steps. Preserve their
                # empirical token distribution, without allocating model-width probes.
                index = torch.arange(count, device=x.device) * len(x) // count
                x = x[index].float()
                saved[i].append(torch.stack([a.branches[i].down(x) for a in adapters]).cpu())
            stack.callback(modules[name].register_forward_pre_hook(capture).remove)
        with runtime.mixer.scales(strengths):
            image = runtime.render(prompt, seed, width=width, height=height, steps=10)
    if any(len(steps) != 10 for steps in saved):
        raise ValueError("Incomplete Anima calibration trajectory")
    return [torch.cat(steps, dim=1) for steps in saved], image


@torch.no_grad()
def check_export(runtime, exported, sources, scales, strengths, prompt, seed, width, height):
    """Score the serialized branches on a third, untouched native trajectory."""
    from contextlib import ExitStack
    from particle_slider_merging import retention
    totals = torch.zeros(1 + len(sources), 3, device=runtime.device, dtype=torch.float64)
    modules = dict(runtime.transformer.named_modules())
    with ExitStack() as stack:
        for index, name in enumerate(exported.names):
            def observe(_module, args, i=index):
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
            runtime.render(prompt, seed, width=width, height=height, steps=10)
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
            from .particles import Branch
            for j in range(len(source.branches[0].blocks)):
                branches = []
                for merged in source.branches:
                    part = merged.blocks[j]
                    rank = part.expand.out_features
                    native = Branch(part.down.in_features, merged.up.out_features).to(runtime.device)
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
    metadata = dict(format=FORMAT, architecture=ARCHITECTURE, targets=names,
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


def load_for_runtime(runtime, path):
    from particle_io import ParticleNetwork
    from .provenance import checkpoint_identity_accepted
    from safetensors import safe_open
    from .response_noise import FORMAT as field_format, SCALAR_FORMAT
    import json
    with safe_open(str(path), framework="pt", device="cpu") as f:
        header = f.metadata() or {}
        native = json.loads(header.get("anima", "{}"))
    if native.get("format") in (field_format, SCALAR_FORMAT):
        from .particles import ParticleAdapter
        adapter = ParticleAdapter.for_export(runtime.transformer, path)
        adapter.load_export(path, model_identity=runtime.identity)
        return adapter.to(runtime.device)
    adapter, metadata = ParticleNetwork.load(path)
    if not checkpoint_identity_accepted(metadata["model_identity"], runtime.identity):
        raise ValueError("The adapter belongs to a different Anima runtime")
    modules = dict(runtime.transformer.named_modules())
    for name, branch in zip(adapter.names, adapter.branches, strict=True):
        down = branch.blocks[0].down if hasattr(branch, "blocks") else branch.down
        if tuple(modules[name].weight.shape) != (branch.up.out_features, down.in_features):
            raise ValueError("Adapter projection dimensions differ from the transformer")
    if "network_alpha" in metadata:
        adapter.source_gain = metadata["network_alpha"] / ARCHITECTURE["rank"]
    return adapter.to(runtime.device)

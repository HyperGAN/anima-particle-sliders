"""Fit ordinary rank-8 LoRAs to native particle branches on cached train activations."""
import argparse
import json
import math
from pathlib import Path
import sys
import os
from contextlib import nullcontext

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lumen_studio import execution
import torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file
from lumen_studio.backends.anima import TurboRuntime
from lumen_studio.particles import ParticleAdapter, GENERATOR_GEOMETRY
from lumen_studio.alpha_adapter import AlphaParticleAdapter
from lumen_studio.cache import TargetCache
from lumen_studio.contracts import file_hash


def particle_sample_path(root, name, case, strength, suffix):
    # with_suffix() would turn str0.5 into str0 and collide with Off.
    return root / name / f'case{case}' / f'str{strength:g}{suffix}'


def comfy_name(name):
    name = name.replace('transformer_blocks.', 'blocks.').replace('.attn1.', '.self_attn.').replace('.attn2.', '.cross_attn.')
    for a,b in (('to_q','q_proj'),('to_k','k_proj'),('to_v','v_proj'),('to_out.0','output_proj')):
        name = name.replace(a,b)
    return name


def rank8_factors(up, down, alpha=8):
    # Retain the best rank-8 approximation using the small middle product.
    # The cycle28 native teacher scales its branch by alpha/rank (8/16).
    left, ru = torch.linalg.qr(up, mode="reduced")
    right, rd = torch.linalg.qr(down.T, mode="reduced")
    u, singular, vh = torch.linalg.svd((ru @ rd.T) * (alpha / down.shape[0]), full_matrices=False)
    return (left @ u[:, :8]).contiguous(), ((singular[:8, None] * vh[:8]) @ right.T).contiguous()


def save_loras(adapter, downs, output, variation, teacher):
    native, comfy = {}, {}
    for i, (name, branch, down) in enumerate(zip(adapter.names, adapter.branches, downs)):
        up = branch.up.weight.detach().cpu().contiguous()
        down = down.cpu().contiguous()
        if getattr(adapter, "format", "") in GENERATOR_GEOMETRY:
            up, down = rank8_factors(up, down, getattr(branch, "alpha", 8))
        native[name + '.lora_A.weight'] = down
        native[name + '.lora_B.weight'] = up
        alpha = float(adapter.alphas[i]) if hasattr(adapter, 'alphas') else 8.
        native[name + '.alpha'] = torch.tensor(alpha, dtype=torch.float64)
        prefix = 'diffusion_model.' + comfy_name(name)
        comfy[prefix + '.lora_down.weight'] = down
        comfy[prefix + '.lora_up.weight'] = up
        comfy[prefix + '.alpha'] = torch.tensor(alpha, dtype=torch.float64)
    metadata = dict(format='anima-distilled-rank8-v1', teacher_sha256=file_hash(teacher),
                    method='up-projection-weighted ridge regression on full projection input', rank='8')
    for fmt, values in (('native',native),('comfyui',comfy)):
        folder = output / fmt
        folder.mkdir(parents=True, exist_ok=True)
        save_file(values, str(folder / f'{variation}.safetensors'), metadata=metadata)


def attach_lora(transformer, path, strength):
    if not math.isfinite(strength):
        raise ValueError('LoRA strength must be finite')
    with safe_open(str(path), framework='pt', device='cpu') as handle:
        metadata = handle.metadata() or {}
    if 'anima' in metadata or metadata.get('format', 'anima-distilled-rank8-v1') != 'anima-distilled-rank8-v1':
        raise ValueError('Expected a native ordinary-LoRA checkpoint')
    if 'format' in metadata and metadata.get('rank') != '8':
        raise ValueError('Expected native rank-8 LoRA metadata')
    state = load_file(str(path))
    modules = dict(transformer.named_modules())
    names = sorted(key.removesuffix('.lora_A.weight') for key in state if key.endswith('.lora_A.weight'))
    if not names:
        raise ValueError('Expected nonempty native LoRA A/B projection pairs')
    expected = {name + suffix for name in names for suffix in ('.lora_A.weight', '.lora_B.weight')}
    optional = {name + '.alpha' for name in names}
    if not expected.issubset(state) or set(state) - expected - optional:
        raise ValueError('Unmatched or unexpected native LoRA tensors')
    # Validate every branch before installing any hook. A bad later projection
    # must never leave the earlier projections active on the caller's model.
    branches = []
    for name in names:
        module = modules.get(name)
        down, up = state[name + '.lora_A.weight'], state[name + '.lora_B.weight']
        if (down.ndim != 2 or up.ndim != 2 or down.shape[0] < 1 or up.shape[1] != down.shape[0]
                or ('format' in metadata and down.shape[0] != 8)):
            raise ValueError(f'Invalid native LoRA rank or matrices: {name}')
        weight = getattr(module, 'weight', None)
        if not isinstance(weight, torch.Tensor) or tuple(weight.shape) != (up.shape[0], down.shape[1]):
            raise ValueError(f'Native LoRA target or projection shape differs: {name}')
        if any(not value.is_floating_point() or not torch.isfinite(value).all() for value in (down, up)):
            raise ValueError(f'Native LoRA matrices must be finite floating tensors: {name}')
        alpha = state.get(name + '.alpha', torch.tensor(float(down.shape[0])))
        if alpha.ndim != 0 or not alpha.is_floating_point() or not 0 < float(alpha) < math.inf:
            raise ValueError('LoRA alpha must be a finite positive floating scalar')
        scale = strength * float(alpha) / down.shape[0]
        if not math.isfinite(scale):
            raise ValueError('Effective LoRA scale must be finite')
        down = down.to(device=weight.device, dtype=torch.float32)
        up = up.to(device=weight.device, dtype=torch.float32)
        if any(not torch.isfinite(value).all() for value in (down, up)):
            raise ValueError(f'Native LoRA matrices must remain finite in FP32: {name}')
        branches.append((module, down, up, scale))
    handles = []
    try:
        for module, down, up, scale in branches:
            def hook(module,args,output,down=down,up=up,scale=scale):
                if strength == 0: return output
                x = args[0].float()
                delta = (x @ down.to(x.device).T) @ up.to(x.device).T
                return output + (scale * delta).to(output.dtype)
            handles.append(module.register_forward_hook(hook))
    except Exception:
        for handle in handles:
            handle.remove()
        raise
    return handles


@torch.no_grad()
def collect(runtime, adapter, cache, *, training, tokens_per_case=32):
    if type(tokens_per_case) is not int or tokens_per_case < 1:
        raise ValueError("tokens_per_case must be positive")
    inputs = [[] for _ in adapter.names]
    targets = [[] for _ in adapter.names]
    modules = dict(runtime.transformer.named_modules())
    handles = []
    captured = 0
    selected = ({("neutral", i) for i in (0, 2, 4, 6)} | {("positive", 9)} if training
                else {("positive", 1), ("positive", 5), ("neutral", 8)})
    steps = cache.index.get("identity", {}).get("steps", 10)
    selected = {(side, round(index * (steps - 1) / 9)) for side, index in selected}
    try:
        for i, name in enumerate(adapter.names):
            def hook(module, args, output, i=i):
                x = args[0].detach().reshape(-1, args[0].shape[-1])
                count = min(tokens_per_case, len(x))
                # Stratify tokens across the full sequence, varying positions between passes.
                offsets = torch.arange(count, device=x.device) * len(x) // count
                indices = (offsets + captured) % len(x)
                x = x[indices].float()
                branch = adapter.branches[i]
                if getattr(adapter, "architecture", {}).get("router_sequence_mean"):
                    # Sample the teacher's outputs after computing context over its full sequence.
                    projected = branch.down(args[0].detach().float())
                    target = branch.routed(projected, adapter.particles)
                    y = target.reshape(-1, target.shape[-1])[indices]
                else:
                    y = branch.routed(branch.down(x), adapter.particles)
                inputs[i].append(x.cpu())
                targets[i].append(y.cpu())

            handles.append(modules[name].register_forward_hook(hook))
        offset = 0
        for shard in cache.index["shards"]:
            for position in range(shard["count"]):
                record = cache[offset + position]
                if (record["trajectory"], record.get("step_index", record["position"])) not in selected:
                    continue
                runtime.predict(record["latent"].to(runtime.device), record["timestep"], record["embedding"])
                captured += 1
            offset += shard["count"]
    finally:
        for handle in handles:
            handle.remove()
    if not captured:
        raise ValueError("Target cache contains no distillation observations for this split")
    return [(torch.cat(x), torch.cat(y)) for x, y in zip(inputs, targets, strict=True)]


def fit_projection(x, y, up, ridge_fraction=.01):
    """Minimize output-space squared error with an L2 penalty on the fitted down matrix."""
    # In the eigenbasis of B'B the ridge problem separates into rank small right-hand sides.
    # Use the smaller Gram matrix so memory is bounded by input width for long captures.
    metric, basis = torch.linalg.eigh(up.T @ up)
    metric = metric.clamp_min(0) / metric.clamp_min(0).mean().clamp_min(1e-20)
    dual = x.shape[0] < x.shape[1]
    gram = x @ x.T if dual else x.T @ x
    ridge = ridge_fraction * (x.square().sum() / len(x)).clamp_min(1e-8)
    spectrum, directions = torch.linalg.eigh(gram)
    scaled = spectrum.clamp_min(0)[:, None] * metric
    factors = metric / (scaled + ridge)
    targets = y @ basis if dual else x.T @ (y @ basis)
    solution = directions @ ((directions.T @ targets) * factors)
    down = basis @ (solution.T @ x if dual else solution.T)
    if not torch.isfinite(down).all():
        raise FloatingPointError("Non-finite fitted projection")
    return down, ridge


@torch.no_grad()
def fit(adapter, train, dev):
    downs=[]; reports=[]
    # Fixed ridge chosen before held-out evaluation. One solve per projection.
    for i,(branch,(xc,yc),(xv,yv)) in enumerate(zip(adapter.branches,train,dev)):
        device=branch.up.weight.device
        x,y=xc.to(device),yc.to(device)
        up=branch.up.weight.float()
        down,ridge=fit_projection(x,y,up)
        xdev, truth = xv.to(device), yv.to(device)
        target = truth @ up.T
        if getattr(adapter, "format", "") in GENERATOR_GEOMETRY:
            compressed_up, compressed_down = rank8_factors(up, down, getattr(branch, "alpha", 8))
            target = target * (getattr(branch, "alpha", 8) / up.shape[1])
            delta = (xdev @ compressed_down.T) @ compressed_up.T - target
        else:
            delta = (xdev @ down.T - truth) @ up.T
        error=float(delta.square().sum()); norm=float(target.square().sum())
        reports.append(dict(target=adapter.names[i],train_tokens=len(x),dev_tokens=len(xv),
            ridge=float(ridge),squared_error=error,teacher_squared_norm=norm,
            relative_mse=error/max(norm,1e-20)))
        downs.append(down.cpu())
        if i%28==0: print('fit',i,len(adapter.names),flush=True)
    total=sum(r['squared_error'] for r in reports)/max(sum(r['teacher_squared_norm'] for r in reports),1e-20)
    return downs,dict(heldout_projection_relative_mse=total,projections=reports)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True,help='Prepared model, targets and runs')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=Path,required=True,help='JSON release sample requests')
    p.add_argument('--particle-samples-output',type=Path)
    p.add_argument('--variation', help='Variation from the prepared target caches')
    p.add_argument('--tokens-per-case', type=int, default=32)
    p.add_argument('--gpu-memory-gib', type=float, default=19)
    p.add_argument('--export-name', help='Public filename stem; does not change the training identity')
    p.add_argument('--teacher', type=Path, help='Exact original or alpha-bearing native teacher')
    p.add_argument('--strengths', type=float, nargs='+', default=[1,3,5])
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    if not 0 < args.gpu_memory_gib < math.inf:
        p.error('--gpu-memory-gib must be finite and positive')
    torch.cuda.set_per_process_memory_fraction(min(1., args.gpu_memory_gib * 2**30 /
                                                  torch.cuda.get_device_properties(0).total_memory))
    runtime=TurboRuntime(args.root/'model','cuda:0')
    samples=json.loads(args.samples.read_text())
    if (args.teacher or args.export_name) and not args.variation:
        raise ValueError('A teacher or export name requires one selected variation')
    variations = [args.variation] if args.variation else sorted(
        cache.parent.parent.name for cache in (args.root / 'targets').glob('*/train/index.json')
        if (cache.parent.parent / 'dev/index.json').is_file()
    )
    if not variations:
        raise ValueError("No prepared train and dev target caches found")
    for variation in variations:
        export_name=args.export_name or variation
        if any(not name or name in ('.', '..') or Path(name).name != name
               for name in (variation, export_name)):
            raise ValueError('Export name must be a filename stem')
        run = args.root / 'runs' / variation
        teacher = args.teacher
        if teacher is None:
            if (run / 'result.json').is_file():
                result = json.loads((run / 'result.json').read_text())
                teacher = run / result['slider']
                if file_hash(teacher) != result['raw']['sha256']:
                    raise ValueError("Selected teacher differs from the recorded RAW")
            else:
                checkpoints = sorted(run.glob('raw-[0-9][0-9][0-9][0-9][0-9][0-9].safetensors'))
                teacher = checkpoints[-1] if checkpoints else run / 'ema-001600.safetensors'
        if not teacher.is_file():
            raise ValueError(f"No checkpoint for {variation}. Supply --teacher with its exact path.")
        adapter=AlphaParticleAdapter(runtime.transformer).to(runtime.device)
        adapter.load_export(teacher,model_identity=runtime.identity)
        adapter.requires_grad_(False).eval()
        runtime.mixer.add(variation,adapter)
        report_path=args.output/f'{export_name}-evaluation.json'
        complete=report_path.exists() and all((args.output/fmt/f'{export_name}.safetensors').exists() for fmt in ('native','comfyui'))
        if complete:
            report=json.loads(report_path.read_text())
            if report['teacher_sha256']!=file_hash(teacher):raise ValueError('Resume teacher changed')
        else:
            with runtime.mixer.scales({variation:1.}):
                train_cache=TargetCache(args.root/'targets'/variation/'train')
                dev_cache=TargetCache(args.root/'targets'/variation/'dev')
                train=collect(runtime,adapter,train_cache,training=True,tokens_per_case=args.tokens_per_case)
                dev=collect(runtime,adapter,dev_cache,training=False,tokens_per_case=args.tokens_per_case)
        if args.particle_samples_output:
            for sample in samples:
                if sample['variation'] != variation: continue
                dest=particle_sample_path(args.particle_samples_output,export_name,sample['case'],sample['strength'],'.png')
                if dest.exists() and dest.with_suffix('.json').exists(): continue
                payload=sample['payload']
                with runtime.mixer.scales({variation:sample['strength']}):
                    image=runtime.render(payload['prompt'],payload['seed'],payload['width'],payload['height'],payload['steps'])
                dest.parent.mkdir(parents=True,exist_ok=True)
                image.save(dest)
                dest.with_suffix('.json').write_text(json.dumps(dict(**payload,format='particles',
                    strength=sample['strength'],split='dev',model_identity=runtime.identity,
                    adapter_sha256=file_hash(teacher)),indent=2)+'\n')
                print('particle',dest.name,flush=True)
        if not complete:
            downs,report=fit(adapter,train,dev)
            save_loras(adapter,downs,args.output,export_name,teacher)
            report.update(variation=variation,export_name=export_name,teacher_sha256=file_hash(teacher),
                method='rank8-output-weighted-ridge',ridge_fraction=.01, tokens_per_case=args.tokens_per_case,
                train_cache_sha256=train_cache.index['fingerprint'],dev_cache_sha256=dev_cache.index['fingerprint'])
            report_path.write_text(json.dumps(report,indent=2)+'\n')
            del train,dev,downs
        runtime.mixer.close()
        for sample in samples:
            if sample['variation'] != variation or sample['strength'] not in args.strengths: continue
            payload=sample['payload']; strength=sample['strength']
            name=f"{export_name}-case{sample['case']}-str{strength:g}"
            dest=args.output/'samples'; dest.mkdir(exist_ok=True)
            if (dest/(name+'.png')).exists() and (dest/(name+'.json')).exists():continue
            path=args.output/'native'/f'{export_name}.safetensors'
            handles=attach_lora(runtime.transformer,path,strength)
            try:
                image=runtime.render(payload['prompt'],payload['seed'],payload['width'],payload['height'],payload['steps'])
            finally:
                for h in handles:h.remove()
            name=f"{export_name}-case{sample['case']}-str{strength:g}"
            dest=args.output/'samples'; dest.mkdir(exist_ok=True)
            image.save(dest/(name+'.png'))
            (dest/(name+'.json')).write_text(json.dumps(dict(**payload,format='distilled',
                strength=strength,split='dev',model_identity=runtime.identity,
                teacher_sha256=file_hash(teacher),adapter_sha256=file_hash(path)),indent=2)+'\n')
            print('rendered',name,flush=True)
    runtime.close()

if __name__=='__main__':
    from lumen_studio.coordinator import GpuLease
    lease = os.environ.get('ANIMA_GPU_LEASE')
    with GpuLease(Path('/tmp'), lease) if lease else nullcontext():
        main()

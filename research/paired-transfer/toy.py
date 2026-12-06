"""Train a candidate on a frozen miniature Cosmos DiT through the Anima product trainer."""
import argparse
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time

import torch
from diffusers import CosmosTransformer3DModel

from lumen_studio.backends.anima import TurboRuntime
from lumen_studio.cache import TargetCache, save_tensor_file
from lumen_studio.comparison import V2
from lumen_studio.contracts import atomic_json, digest, file_hash
from lumen_studio.particles import Mixer
from lumen_studio_scoped import open_training

BASE = "paired-cycle28"
GAINS = (.25, .5, .75, 1., 1.25, 1.5, 2., 2.5, 3., 4., 5.)
TIMES = (900., 650., 400., 150.)
GROUPS = ("single", "two-subject", "wide", "cluttered")
VARIATION = "toy-paired-transfer"


@dataclass(frozen=True)
class Recipe:
    sigma: float = .15
    width: int = 128
    coordinates: str = "absolute"


COSMOS = "toy-random-cosmos-one-block"
UNET = "toy-random-conditional-unet"


class UNetToyRuntime(TurboRuntime):
    def predict(self, latent, timestep, embedding):
        if latent.ndim != 5 or latent.shape[2] != 1:
            raise ValueError("The toy U-Net accepts single-frame response fields")
        image = latent.squeeze(2).to(device=self.device, dtype=self.dtype)
        time = torch.as_tensor(timestep, device=self.device).expand(image.shape[0])

        def field(caption):
            return self.transformer(image, time, encoder_hidden_states=caption.to(self.device, self.dtype),
                                    return_dict=False)[0].unsqueeze(2).float()
        if getattr(self.mixer, "uses_input_field", False):
            return self.mixer.input_field(embedding.to(self.device), self.dtype, field)
        return field(embedding)


def runtime(seed, device, backbone=COSMOS, *, trajectory_schedule="legacy4"):
    torch.manual_seed(seed)
    if backbone == COSMOS:
        rt = TurboRuntime.__new__(TurboRuntime)
        transformer = CosmosTransformer3DModel(
            in_channels=8, out_channels=8, num_attention_heads=2, attention_head_dim=32,
            num_layers=1, mlp_ratio=2, text_embed_dim=16, adaln_lora_dim=8,
            max_size=(2, 4, 4), patch_size=(1, 1, 1), extra_pos_embed_type=None)
    elif backbone == UNET:
        from diffusers import UNet2DConditionModel
        rt = UNetToyRuntime.__new__(UNetToyRuntime)
        transformer = UNet2DConditionModel(
            sample_size=4, in_channels=8, out_channels=8, layers_per_block=1,
            block_out_channels=(16, 32), cross_attention_dim=16, attention_head_dim=4,
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), norm_num_groups=4)
    else:
        raise ValueError(f"Unknown toy backbone {backbone}")
    rt.device, rt.dtype, rt.scale = torch.device(device), torch.bfloat16, 1
    rt.transformer = transformer.to(rt.device, rt.dtype).requires_grad_(False).eval()
    rt.mixer = Mixer(rt.transformer)
    rt.pipe = SimpleNamespace(scheduler=SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000)))
    rt.identity = dict(model=backbone, seed=seed, protocol=2)
    if trajectory_schedule == "studio10":
        from diffusers import FlowMatchEulerDiscreteScheduler
        lock = Path(__file__).resolve().parents[2] / "configs/anima/converted-model.lock.json"
        defaults = json.loads(lock.read_text())["defaults"]
        if (defaults["scheduler"], defaults["steps"]) != ("FlowMatchEulerDiscreteScheduler", 10):
            raise ValueError("Expected the locked ten-step Turbo scheduler")
        rt.pipe.scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=defaults["shift"])
        rt.teacher_times = tuple(rt.scheduler(10).timesteps.cpu().tolist())
        rt.identity["trajectory_schedule"] = trajectory_schedule
    elif trajectory_schedule != "legacy4":
        raise ValueError("Unknown trajectory schedule")
    return rt


def scenes(seed, count, device):
    rng = torch.Generator().manual_seed(seed)
    group = torch.arange(count) % len(GROUPS)
    latent = torch.randn(count, 8, 1, 4, 4, generator=rng)
    tokens = torch.randn(count, 4, 16, generator=rng)
    # Families vary in spatial composition and subject context. The same edit request
    # modifies the first context token in all families. The other three stay intact.
    latent[group == 0, :, :, 1:3, 1:3] += 1.5
    latent[group == 1, :, :, :, ::2] += 1.5
    latent[group == 2, :, :, :2, :] -= 1.5
    latent[group == 3] *= 1.7
    tokens[:, 0] += .5 * tokens[:, 1]
    tokens[group == 1, 2] += tokens[group == 1, 1]
    tokens[group == 3, 3] *= 2
    positive = tokens.clone()
    positive[:, 0, :4] += torch.tensor([2.0, -1.5, 1.0, 2.5])
    return tuple(t.to(device) for t in (latent, tokens, positive, group))


@torch.no_grad()
def trajectory(rt, latent, tokens, *, predict=None):
    if rt.identity.get("trajectory_schedule") == "studio10":
        scheduler = rt.scheduler(10)
        states = []
        x = latent.float()
        for t in scheduler.timesteps:
            field = (predict or rt.predict)(x, t, tokens)
            states.append((x, field))
            x = rt.step(scheduler, field, t, x)
            if predict is not None and hasattr(predict, "after_step"):
                x = predict.after_step(x, t)
        return states, x.float()
    x = latent.to(rt.dtype)
    states = []
    for t in TIMES:
        field = (predict or rt.predict)(x, t, tokens)
        states.append((x, field))
        x = (x.float() - .25 * field.to(rt.dtype).float()).to(rt.dtype)
    return states, x.float()


@torch.no_grad()
def training_cache(root, rt, seed, *, scene_batch=None, teacher_id=None, teacher_field=None):
    root.mkdir()
    x, tokens, positive, _ = scenes(seed, 64, rt.device) if scene_batch is None else scene_batch
    neutral_path, _ = trajectory(rt, x, tokens)
    positive_path, _ = trajectory(rt, x, positive, predict=teacher_field)
    identity = dict(model=rt.identity, split="train", variation=VARIATION, manifest_sha256=digest([seed, 64]))
    if teacher_id is not None:
        identity["teacher"] = teacher_id
    fingerprint = digest(identity)
    times = getattr(rt, "teacher_times", TIMES)
    records = [[] for _ in range(len(x))]
    for path_name, path in (("neutral", neutral_path), ("positive", positive_path)):
        for pos, (latent, _) in enumerate(path):
            field = rt.predict(latent, times[pos], tokens)
            teacher = (teacher_field or rt.predict)(latent, times[pos], positive)
            for i, row in enumerate(records):
                row.append(dict(latent=latent[i:i+1].cpu().clone(), neutral=field[i:i+1].cpu().clone(),
                                positive=teacher[i:i+1].cpu().clone(), timestep=times[pos], position=pos,
                                trajectory=path_name))
    shards = []
    for i, row in enumerate(records):
        p = root / f"scene-{i}.pt"
        save_tensor_file(p, dict(fingerprint=fingerprint, records=row, embedding=tokens[i:i+1].cpu(),
                                 row=dict(id=f"scene-{i}"), seed=seed+i))
        shards.append(dict(path=p.name, sha256=file_hash(p), count=len(row)))
    atomic_json(root / "index.json", dict(identity=identity, input_fingerprint=fingerprint,
                                         fingerprint=digest(dict(input=fingerprint, shards=shards)), shards=shards))
    return TargetCache(root), tokens, positive


def scene_scores(off, target, on):
    intended = (target-off).flatten(1).double()
    change = (on-off).flatten(1).double()
    energy = intended.square().sum(1)
    if not torch.all(energy > 1e-8):
        raise ValueError("Teacher must demonstrate a measurable edit in each scene")
    gain = (change*intended).sum(1) / energy
    effect = (1 - (1-gain).abs()).clamp(0, 1)
    collateral = (change-gain[:, None]*intended).square().sum(1) / energy
    match = 1 / (1 + collateral)
    return effect * (.9 + .1 * match), effect, match


@torch.no_grad()
def panel(rt, seed, count):
    x, tokens, positive, families = scenes(seed, count, rt.device)
    with rt.mixer.scales({}):
        _, off = trajectory(rt, x, tokens)
        _, half_target = trajectory(rt, x, (tokens + positive)*.5)
        _, full_target = trajectory(rt, x, positive)
    return x, tokens, families, off, half_target, full_target


@torch.no_grad()
def measure(rt, data, gain, cache):
    x, tokens, families, off, half_target, full_target = data
    # Measure the path at half and full dose after choosing one common gain.
    def prediction(alpha):
        if alpha not in cache:
            with rt.mixer.scales({VARIATION: alpha}):
                _, cache[alpha] = trajectory(rt, x, tokens)
        return cache[alpha]
    half = scene_scores(off, half_target, prediction(.5 * gain))
    full = scene_scores(off, full_target, prediction(gain))
    case = 100 * (half[0] + 2 * full[0]) / 3
    families_scored = {group:case[families == i].mean().item() for i,group in enumerate(GROUPS)}
    if not all(math.isfinite(s) for s in families_scored.values()):
        raise ValueError("Incomplete or non-finite score")
    return dict(score=case.mean().item(), families=families_scored, strength=gain,
                half_effect=half[1].mean().item(), full_effect=full[1].mean().item(),
                half_match=half[2].mean().item(), full_match=full[2].mean().item())


def run(args):
    recipe = Recipe(args.sigma, args.width, args.coordinates)
    rt = runtime(args.seed, args.device)
    t0 = time.monotonic()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        cache, tokens, positive = training_cache(root/"teachers", rt, args.seed+10000)
        # Admission independently reproduces the cached teacher on the same native inputs.
        def admit(request):
            if request["cache_fingerprint"] != cache.index["fingerprint"] or request["model_identity"] != rt.identity:
                return False
            with torch.no_grad(), rt.mixer.scales({}):
                for i in (0, 19, 63):
                    row = cache[i*8+3]
                    for key, context in (("neutral", tokens), ("positive", positive)):
                        generated = rt.predict(row["latent"].to(rt.device), row["timestep"], context[i:i+1])
                        torch.testing.assert_close(generated.cpu(), row[key], atol=.025, rtol=.015)
            return True
        train = open_training(rt, cache, root/"fit", VARIATION, mode="fresh", cohort_id="paired-transfer-toy",
                              architecture=V2, paired_spectral_norm=True, pair_width=recipe.width,
                              pair_coordinates=recipe.coordinates, sigma=recipe.sigma,
                              seed=args.seed, preset="unified_v17", response_scale=1., batch_size=2,
                              total_steps=1024, lr=.00075, d_lr_mult=12., prior_lr_mult=40.,
                              ema_decay=None, native_admission=admit)
        try:
            for step in range(1, args.steps+1):
                metrics = train.update()
                if step % 64 == 0:
                    print(f"update {step} d_loss {metrics['d_loss']:.4f}", flush=True)
            cal = panel(rt, args.seed+20000, 64)
            predictions = {}
            calibration = [measure(rt, cal, gain, predictions) for gain in GAINS]
            selected = max(calibration, key=lambda p:(p["score"], -p["strength"]))
            measured = measure(rt, panel(rt, args.seed+30000, 128), selected["strength"], {})
            result = dict(protocol="paired-effect-transfer-v2", seed=args.seed, recipe=asdict(recipe),
                          steps=args.steps, **measured, calibration=calibration,
                          geometry=train.options["geometry"], options=train.options,
                          pg_version=version("particlegan"), source=file_hash(Path(__file__)),
                          gpu=torch.cuda.get_device_name() if rt.device.type=="cuda" else "cpu",
                          seconds=time.monotonic()-t0)
            atomic_json(args.output, result)
            print(f"score={measured['score']:.4f} strength={measured['strength']:g}", flush=True)
        finally:
            train.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--sigma", type=float, default=.15)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--coordinates", choices=("absolute", "edit"), default="absolute")
    parser.add_argument("--steps", type=int, default=448)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())

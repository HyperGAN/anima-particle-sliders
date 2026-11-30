"""Regular Anima sampling with classifier-free guidance and DPM-Solver++(2M)."""
from collections import OrderedDict
import json
from pathlib import Path

import torch

from .anima import TurboRuntime
from ..contracts import file_hash
from ..model_profiles import model_profile
from ..particles import Mixer
from ..provenance import model_identity, verify_environment


class DPM2MScheduler:
    """DPM++ midpoint multistep update on a simple, flow-shifted sigma grid."""

    def __init__(self, steps, shift, training_steps, device):
        stride = training_steps / steps
        t = torch.tensor([1 - int(i * stride) / training_steps for i in range(steps)],
                         dtype=torch.float32, device=device)
        sigma = shift * t / (1 + (shift - 1) * t)
        self.sigmas = torch.cat([sigma, sigma.new_zeros(1)])
        self.timesteps = sigma * training_steps
        self.index = 0
        self.previous = None

    def advance(self, velocity, latent):
        i = self.index
        sigma, next_sigma = self.sigmas[i:i + 2]
        denoised = latent.float() - sigma * velocity.float()
        self.index += 1
        if self.index == len(self.timesteps):
            return denoised
        estimate = denoised
        if self.previous is not None:
            h = torch.log(sigma / next_sigma)
            h_last = torch.log(self.sigmas[i - 1] / sigma)
            estimate = denoised + (0.5 * h / h_last) * (denoised - self.previous)
        self.previous = denoised
        return torch.lerp(estimate, latent.float(), next_sigma / sigma)


class RegularRuntime(TurboRuntime):
    """Share Anima's encoder, frozen velocity model, seed law and VAE with Turbo."""

    def __init__(self, model_dir, device="cuda:0", *, verify=True, checkpointing=False):
        from diffusers import AnimaModularPipeline

        self.model_dir = Path(model_dir).resolve()
        self.sampling = model_profile(self.model_dir)
        self.lock = json.loads((self.model_dir / "anima-lock.json").read_text())
        if self.sampling.mode != "non-turbo":
            raise ValueError("Expected a prepared non-Turbo Anima model")
        if verify:
            verify_environment()
            for name, expected in self.lock["files"].items():
                if file_hash(self.model_dir / name) != expected:
                    raise ValueError(f"Model file hash mismatch: {name}")
        self.identity = model_identity(self.model_dir)
        self.device, self.dtype = torch.device(device), torch.bfloat16
        # Modular indexes retain absolute conversion paths. Load components
        # from the same local directory whose bytes were just verified.
        index = json.loads((self.model_dir / "modular_model_index.json").read_text())
        for name, spec in index.items():
            if isinstance(spec, list):
                if spec[2]["subfolder"] != name or name != Path(name).name:
                    raise ValueError(f"Unexpected component location for {name}")
                spec[2]["pretrained_model_name_or_path"] = str(self.model_dir)
        self.pipe = AnimaModularPipeline(modular_config_dict=index)
        self.pipe.load_components(dtype=self.dtype, local_files_only=True)
        for name in ("transformer", "text_encoder", "text_conditioner", "vae"):
            getattr(self.pipe, name).requires_grad_(False).eval().to(self.device)
        self.transformer = self.pipe.transformer
        if checkpointing:
            self.transformer.enable_gradient_checkpointing()
        self.mixer = Mixer(self.transformer)
        self.embeddings, self.embedding_limit = OrderedDict(), 256
        self.scale, self.channels = self.pipe.vae_scale_factor, self.transformer.config.in_channels

    def scheduler(self, steps):
        if steps != self.sampling.steps:
            raise ValueError("Sampling steps differ from the prepared non-Turbo profile")
        return DPM2MScheduler(steps, self.sampling.shift, self.pipe.scheduler.config.num_train_timesteps,
                              self.device)

    def step(self, scheduler, velocity, timestep, latent):
        # Train on raw conditional velocity. Apply CFG only when advancing
        # the path, with an empty prompt and the frozen negative branch.
        if self.sampling.cfg != 1:
            with self.mixer.scales({}):
                negative = self.predict(latent, timestep, self.encode(""))
            velocity = negative + self.sampling.cfg * (velocity - negative)
        return scheduler.advance(velocity, latent)

    @torch.no_grad()
    def render(self, prompt, seed, width=768, height=768, steps=None, progress=None, cancelled=None):
        return super().render(prompt, seed, width, height, self.sampling.steps if steps is None else steps,
                              progress, cancelled)

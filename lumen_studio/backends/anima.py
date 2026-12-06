"""One frozen Turbo runtime for target preparation, probes and Studio rendering."""
from __future__ import annotations

from collections import OrderedDict
import gc
import json
from math import isfinite
from pathlib import Path

import numpy as np
import torch

from ..contracts import digest, file_hash
from ..particles import Mixer
from ..provenance import model_identity, verify_environment


from ..runtime import Cancelled


class TurboRuntime:
    def __init__(self, model_dir, device="cuda:1", *, verify=True, checkpointing=False):
        from diffusers import ModularPipeline
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.lock = json.loads((self.model_dir / "anima-lock.json").read_text())
        if self.lock["model"] != "circlestone-labs/Anima:turbo-v1.1":
            raise ValueError("Expected the pinned official Turbo v1.1 conversion")
        if verify:
            verify_environment()
            for name, expected in self.lock["files"].items():
                if file_hash(self.model_dir / name) != expected:
                    raise ValueError(f"Model file hash mismatch: {name}")
        self.identity = model_identity(self.model_dir)
        self.pipe = ModularPipeline.from_pretrained(str(self.model_dir), local_files_only=True)
        self.pipe.load_components(dtype=self.dtype)
        for name in ("transformer", "text_encoder", "text_conditioner", "vae"):
            module = getattr(self.pipe, name)
            module.requires_grad_(False).eval().to(device=self.device)
        self.transformer = self.pipe.transformer
        if checkpointing:
            self.transformer.enable_gradient_checkpointing()
        self.mixer = Mixer(self.transformer)
        self.embeddings = OrderedDict()
        self.embedding_limit = 256
        self.scale = self.pipe.vae_scale_factor
        self.channels = self.transformer.config.in_channels

    @torch.no_grad()
    def encode(self, prompt):
        if prompt in self.embeddings:
            self.embeddings.move_to_end(prompt)
            return self.embeddings[prompt].to(self.device)
        tok = self.pipe.tokenizer([prompt], padding="longest", max_length=512,
                                   truncation=True, return_tensors="pt")
        ids, mask = tok.input_ids.to(self.device), tok.attention_mask.to(self.device)
        if ids.shape[-1] == 0:
            ids, mask = ids.new_zeros((1, 1)), mask.new_zeros((1, 1))
        qwen = self.pipe.text_encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        qwen = qwen * mask.to(qwen.dtype).unsqueeze(-1)
        t5 = self.pipe.t5_tokenizer([prompt], padding="longest", max_length=512,
                                    truncation=True, return_tensors="pt")
        embed = self.pipe.text_conditioner(source_hidden_states=qwen,
            target_input_ids=t5.input_ids.to(self.device), target_attention_mask=t5.attention_mask.to(self.device),
            source_attention_mask=mask)
        self.embeddings[prompt] = embed.detach().cpu()
        if len(self.embeddings) > self.embedding_limit:
            self.embeddings.popitem(last=False)
        return embed

    def scheduler(self, steps):
        if steps not in (8, 10, 12):
            raise ValueError("Turbo uses 8, 10, or 12 steps")
        sched = self.pipe.scheduler.from_config(self.pipe.scheduler.config)
        sched.set_timesteps(sigmas=np.linspace(1., 1 / steps, steps), device=self.device)
        sched.set_begin_index(0)
        return sched

    def noise(self, seed, width, height):
        if width % 16 or height % 16 or min(width, height) < 512 or max(width, height) > 1536:
            raise ValueError("Image dimensions must be 512–1536 and divisible by 16")
        # CPU noise makes seeds stable across GPU handoffs and worker restarts.
        g = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(1, self.channels, 1, height // self.scale, width // self.scale,
                           generator=g, dtype=torch.float32).to(self.device)

    def predict(self, latent, timestep, embedding):
        if latent.ndim != 5 or latent.shape[2] != 1:
            raise ValueError("Anima image latents must retain the singleton time axis")
        t = torch.as_tensor(timestep, device=self.device).reshape(-1).expand(latent.shape[0])
        t = t.to(self.dtype) / self.pipe.scheduler.config.num_train_timesteps
        def field(text, *, copies=1):
            x = latent.to(self.dtype)
            steps = t
            if copies != 1:
                if len(text) != copies * len(x):
                    raise ValueError("Each caption perturbation needs the same batch of native latents")
                x = x.repeat(copies, 1, 1, 1, 1)
                steps = t.repeat(copies)
            return self.transformer(hidden_states=x, timestep=steps,
                encoder_hidden_states=text.to(device=self.device,dtype=self.dtype),
                padding_mask=torch.zeros(1,1,latent.shape[-2]*self.scale,latent.shape[-1]*self.scale,
                                         device=self.device,dtype=self.dtype),return_dict=False)[0].float()
        if getattr(getattr(self,"mixer",None),"uses_input_field",False):
            return self.mixer.input_field(embedding.to(self.device),self.dtype,field)
        return field(embedding)

    @torch.no_grad()
    def decode(self, latent):
        vae = self.pipe.vae
        mean = torch.tensor(vae.config.latents_mean, device=self.device, dtype=self.dtype).view(1, -1, 1, 1, 1)
        inv_std = 1 / torch.tensor(vae.config.latents_std, device=self.device, dtype=self.dtype).view(1, -1, 1, 1, 1)
        decoded = vae.decode(latent.to(self.dtype) / inv_std + mean, return_dict=False)[0][:, :, 0]
        return self.pipe.image_processor.postprocess(decoded, output_type="pil")[0]

    def step(self, scheduler, velocity, timestep, latent):
        # FlowMatchEuler casts its result to model_output.dtype. The official
        # Anima denoiser emits bf16; preserve that rounding in every trajectory.
        return scheduler.step(velocity.to(self.dtype), timestep, latent, return_dict=False)[0]

    @torch.no_grad()
    def render(self, prompt, seed, width=768, height=768, steps=10, progress=None, cancelled=None):
        image, _ = self._render_euler(prompt, seed, width, height, steps, progress, cancelled)
        return image

    def _render_euler(self, prompt, seed, width, height, steps, progress, cancelled, edit_velocity=None):
        embedding = self.encode(prompt)
        latent = self.noise(seed, width, height)
        scheduler = self.scheduler(steps)
        for index, timestep in enumerate(scheduler.timesteps):
            if cancelled and cancelled():
                raise Cancelled("Generation cancelled")
            velocity = self.predict(latent, timestep, embedding)
            if edit_velocity is not None:
                velocity = edit_velocity(velocity)
            latent = self.step(scheduler, velocity, timestep, latent)
            if progress:
                progress((index + 1) / steps)
        return self.decode(latent), scheduler

    @torch.no_grad()
    def render_spsr(self, prompt, seed, *, steering, width=768, height=768, steps=10,
                    progress=None, cancelled=None):
        """Apply a fitted S-PSR edit to the native velocity before each Euler update."""
        from particle_sliders.prompt_steering import PromptSteering

        if not isinstance(steering, PromptSteering) or steering.probe.in_features != self.channels:
            raise ValueError("Anima S-PSR requires a fitted probe in native velocity channels")
        device = steering.probe.weight.device
        if (device.type != self.device.type or (self.device.index is not None and device != self.device)
                or any(value.dtype != torch.float32 or value.device != device
                       or not torch.isfinite(value).all() for value in steering.parameters())):
            raise ValueError("The fitted S-PSR parameters must be finite FP32 tensors on the native device")

        coefficients = []

        def edit_velocity(velocity):
            if (velocity.ndim != 5 or velocity.shape[1] != self.channels
                    or velocity.device != device or not velocity.is_floating_point()):
                raise ValueError("Expected the native Anima velocity field for the fitted S-PSR probe")
            with torch.autocast(device_type=device.type, enabled=False):
                pooled = velocity.mean(dim=(0, 2, 3, 4), dtype=torch.float32)
                coefficient = steering.coefficients(pooled)
                change = coefficient * steering.direction.weight[0]
                edited = (velocity + change.view(1, -1, 1, 1, 1)).to(velocity.dtype)
            applied = coefficient.item()
            if not isfinite(applied) or not torch.isfinite(edited).all():
                raise ValueError("Nonfinite Anima S-PSR edit")
            coefficients.append(applied)
            return edited

        # The measured intervention edits the base velocity directly.
        with self.mixer.scales({}):
            image, scheduler = self._render_euler(
                prompt, seed, width, height, steps, progress, cancelled, edit_velocity,
            )
        sigmas = scheduler.sigmas.tolist()
        widths = (start - end for start, end in zip(sigmas, sigmas[1:]))
        dose = sum(coefficient * width for coefficient, width in zip(coefficients, widths, strict=True))
        return image, dict(sigmas=sigmas, coefficients=coefficients, sigma_weighted_coefficient=dose)

    def close(self):
        self.mixer.close()
        self.embeddings.clear()
        del self.transformer
        del self.pipe
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

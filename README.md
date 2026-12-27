> **Calculated memory planning:** training **72 GiB VRAM / 24 GiB host RAM** (768×768, B=2, BF16 frozen; FP32 adapter/critic); sampling **20 GiB VRAM / 24 GiB host RAM** (768×768). See [MEMORY.md](MEMORY.md) for checkpointed/phase variants, attention fallback and exact limits. These are conservative calculated budgets, not measured peaks.

# Anima Particle Sliders

For a 512 px Turbo prompt pair, see the [measured Modal settings and their limits](MEMORY.md#modal-pilot-for-a-512-px-turbo-prompt-pair) and [launcher configuration](configs/anima/modal-boxes.json).

**Bad Intent, Final Form, Afterimage, Moonlit, Candlelit, Dusk for Anima Turbo v1.1.** Original particle adapters and ordinary LoRA distills, with strength stored in each file’s alpha.

[Install the native training environment](INSTALL-COHORTS.md#native-vibe-training)
for Anima 0.6.0 with Particle Sliders core 0.20.1, Vibe 0.5.0 and HyperGAN 2.10.1.
Fresh training uses ParticleGAN 0.20.1 Unified v22 with the
`particle-joint2-r16-v1` winner. Sessions use `ema_decay=None` and RAW weights
for training, evaluation, export and inference.

- [Review teachers across scenes](VIBE.md#review-teachers-across-scenes) with `anima-vibe-phrase --review-teachers --teachers-only`. Inspect the private gallery before deciding to train.
- [Train and replay a slider unattended](VIBE.md#unattended-native-training) with `anima-vibe-train` and `anima-vibe-render`.
- Fresh regular and Turbo runs use [ExportV2](VIBE.md#exportv2-for-fresh-training) before selecting a constant strength. [Rank-8 distillation](DISTILLATION.md#fresh-joint2-runs) uses that teacher and gain.
- [Run a federated Joint2 training session](FEDERATED.md) with a master and optional workers.
- [Train on Anima Base or a custom non-Turbo checkpoint](VIBE.md#train-on-a-non-turbo-model).
- [Common sessions and direct training](LIFECYCLE.md)
- [Scoped initialization](docs/explicit-fresh-initialization.md)
- [Optional HNDL backend](HNDL-CANDIDATE.md)
- [Anima `--vibe` instructions, from teacher selection to the released slider](VIBE.md)
- [Saved Candlelit C2 RAW960 results](docs/finished-output-learning-rates.md)
- [Scheduled slider strength](docs/scheduled-strength.md) for the measured Candlelit RAW256 and Final Boss RAW192 profiles and opt-in activation-dependent calibration.
- The Final Boss default is the working Boss score: switched on, the slider should give a final boss that is not broken and has not repainted the scene, and a wilder boss is a higher strength. Every frozen recipe gets its own one-dimensional constant-alpha search. [What ON should mean](docs/post-training/README.md#what-on-should-mean) Rankings recorded before November 26 use the earlier distinct Boss score. [Rankings, matched samples and the archived failed trial](docs/leaderboard.md)

Saved checkpoints and previously published showcase files retain their original
source and dependency profiles.

[Measured Sliders GPU jobs](MEMORY.md#measured-sliders-provider-jobs) · [Provider JSON](docs/modal-provider.json)

## Samples

**Start at strength 1.0.** Every current comparison is **Particle 1 → Distill 1 → Off 0**, with the same prompt, seed, 768 × 768 resolution, 10 Euler steps and CFG 1. These are newly rendered examples from the calibrated files linked below.

Bad Intent adds menacing expressions and close framing. Final Form adds supernatural transformations; Afterimage adds translucent, offset echoes of faces and gestures. Moonlit, Candlelit and Dusk change atmosphere. Distills are linear approximations of the original particles; their images need not match exactly.

### Bad Intent

**Particle · strength 1** → **Distill · strength 1** → **Off · strength 0**

![Bad Intent: Particle first, Distill second, Off third](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/featured-v3-bad-intent-fixed-grin.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/featured-v3/bad-intent/fixed-grin/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/featured-v3/bad-intent/fixed-grin/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/featured-v3/bad-intent/fixed-grin/off.png)

<details><summary>Prompt and seed</summary>

masterpiece, best quality, safe, solo, 1boy, male focus, mature male, adult man age 35, light skin, short curly red hair, blue eyes, neutral expression, closed mouth, looking at viewer, wearing a cream cable-knit sweater and olive trousers, long sleeves, plain fabric, facing viewer, head upright, portrait, head and shoulders, eye-level camera, in a wood-paneled room, anime illustration

Seed: `29027`.

</details>

### Final Form

**Particle · strength 1** → **Distill · strength 1** → **Off · strength 0**

![Final Form: Particle first, Distill second, Off third](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/expanded-v1-final-form-case0.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/expanded-v1/final-form/case0/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/expanded-v1/final-form/case0/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/expanded-v1/final-form/case0/off.png)

<details><summary>Prompt and seed</summary>

masterpiece, best quality, safe, solo, 1girl, mature female, adult woman age 35, tan skin, medium brown skin, long straight slate-blue hair, hazel eyes, neutral expression, closed mouth, looking at viewer, wearing a tobacco-brown coat and black skirt, long sleeves, plain fabric, standing upright, facing viewer, arms at sides, upper body, waist-up view, eye-level camera, in an unadorned stone corridor with bare stone walls, anime illustration

Seed: `29001`.

</details>

### Afterimage

**Particle · strength 1** → **Distill · strength 1** → **Off · strength 0**

![Afterimage: Particle first, Distill second, Off third](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/featured-v4-afterimage-violet-echo.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/featured-v4/afterimage/violet-echo/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/featured-v4/afterimage/violet-echo/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/featured-v4/afterimage/violet-echo/off.png)

<details><summary>Prompt and seed</summary>

anime illustration, one adult man age 35, light skin, short curly red hair, blue eyes, wearing a cream sweater, turning his shoulders and lifting one hand, medium close-up, soft long-exposure ghosting around the moving face and hand, one solid central person, subdued violet lighting, plain dark backdrop

Seed: `29027`.

</details>

### Moonlit

**Particle · strength 1** → **Distill · strength 1** → **Off · strength 0**

![Moonlit: Particle first, Distill second, Off third](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/unit-alpha-moonlit-portrait.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/moonlit/portrait/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/moonlit/portrait/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/moonlit/portrait/off.png)

<details><summary>Prompt and seed</summary>

1boy, male focus, solo, mature male, adult man age 35, light skin, short curly red hair, blue eyes, neutral expression, closed mouth, looking at viewer, wearing a cream cable-knit sweater, crew neck, facing viewer, head upright, close-up portrait, head and shoulders, face filling the frame, eye-level camera, in an unadorned stone corridor with bare stone walls, anime illustration, neutral diffuse illumination, moderate shadow contrast

Seed: `29001`.

</details>

### Candlelit

**Particle · strength 1** → **Distill · strength 1** → **Off · strength 0**

![Candlelit: Particle first, Distill second, Off third](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/unit-alpha-candlelit-portrait.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/candlelit/portrait/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/candlelit/portrait/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/candlelit/portrait/off.png)

<details><summary>Prompt and seed</summary>

1boy, male focus, solo, mature male, adult man age 35, light skin, short curly red hair, blue eyes, neutral expression, closed mouth, looking at viewer, wearing a cream cable-knit sweater, crew neck, facing viewer, head upright, close-up portrait, head and shoulders, face filling the frame, eye-level camera, in an unadorned stone corridor with bare stone walls, anime illustration, neutral diffuse illumination, moderate shadow contrast

Seed: `29001`.

</details>

### Dusk

**Particle · strength 1** → **Distill · strength 1** → **Off · strength 0**

![Dusk: Particle first, Distill second, Off third](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/expanded-v1-dusk-case0.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/expanded-v1/dusk/case0/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/expanded-v1/dusk/case0/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/expanded-v1/dusk/case0/off.png)

<details><summary>Prompt and seed</summary>

masterpiece, best quality, safe, solo, 1girl, mature female, adult woman age 35, tan skin, medium brown skin, long straight slate-blue hair, hazel eyes, neutral expression, closed mouth, looking at viewer, wearing a tobacco-brown coat and black skirt, long sleeves, plain fabric, standing upright, facing viewer, arms at sides, upper body, waist-up view, eye-level camera, in an unadorned stone corridor with bare stone walls, anime illustration, soft illumination, gentle shadows

Seed: `29001`.

</details>

<details><summary>More freshly rendered strength-one comparisons</summary>

### Bad Intent · case1

![Bad Intent: matched strength-one samples, case1](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/balanced-alpha-bad-intent-case1.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/balanced-alpha/bad-intent/case1/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/balanced-alpha/bad-intent/case1/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/balanced-alpha/bad-intent/case1/off.png)

<details><summary>Prompt and seed</summary>

1boy, male focus, mature male, adult man age 35, light skin, short curly red hair, blue eyes, neutral expression, closed mouth, looking at viewer, wearing a cream cable-knit sweater and olive trousers, long sleeves, plain fabric, standing upright, facing viewer, both hands on hips, cowboy shot, thighs in frame, eye-level camera, in an unadorned stone corridor with bare stone walls

Seed: `29001`.

</details>

### Final Form · case1

![Final Form: matched strength-one samples, case1](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/expanded-v1-final-form-case1.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/expanded-v1/final-form/case1/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/expanded-v1/final-form/case1/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/expanded-v1/final-form/case1/off.png)

<details><summary>Prompt and seed</summary>

1boy, male focus, mature male, adult man age 35, light skin, short curly red hair, blue eyes, neutral expression, closed mouth, looking at viewer, wearing a cream cable-knit sweater and olive trousers, long sleeves, plain fabric, standing upright, facing viewer, both hands on hips, cowboy shot, thighs in frame, eye-level camera, in an unadorned stone corridor with bare stone walls

Seed: `29001`.

</details>

### Afterimage · gesture-echo

![Afterimage: matched strength-one samples, gesture-echo](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/featured-v4-afterimage-gesture-echo.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/featured-v4/afterimage/gesture-echo/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/featured-v4/afterimage/gesture-echo/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/featured-v4/afterimage/gesture-echo/off.png)

<details><summary>Prompt and seed</summary>

anime illustration, one adult man age 35, light skin, short curly red hair, blue eyes, wearing a cream sweater, turning his shoulders and lifting one hand, medium close-up, soft long-exposure ghosting around the moving face and hand, one solid central person, subdued violet lighting, plain dark backdrop

Seed: `29001`.

</details>

### Moonlit · case0

![Moonlit: matched strength-one samples, case0](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/unit-alpha-moonlit-case0.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/moonlit/case0/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/moonlit/case0/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/moonlit/case0/off.png)

<details><summary>Prompt and seed</summary>

masterpiece, best quality, safe, solo, 1girl, mature female, adult woman age 35, tan skin, medium brown skin, long straight slate-blue hair, hazel eyes, neutral expression, closed mouth, looking at viewer, wearing a tobacco-brown coat and black skirt, long sleeves, plain fabric, standing upright, facing viewer, arms at sides, upper body, waist-up view, eye-level camera, in an unadorned stone corridor with bare stone walls, anime illustration, neutral diffuse illumination, moderate shadow contrast

Seed: `29001`.

</details>

### Moonlit · case1

![Moonlit: matched strength-one samples, case1](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/unit-alpha-moonlit-case1.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/moonlit/case1/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/moonlit/case1/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/moonlit/case1/off.png)

<details><summary>Prompt and seed</summary>

masterpiece, best quality, safe, solo, 1girl, mature female, adult woman age 35, dark skin, deep brown skin, short silver coils, brown eyes, neutral expression, closed mouth, looking at viewer, wearing a jade high-neck blouse and charcoal trousers, long sleeves, plain fabric, facing viewer, head upright, portrait, head and shoulders, eye-level camera, in a quiet courtyard, anime illustration, neutral diffuse illumination, moderate shadow contrast

Seed: `29001`.

</details>

### Moonlit · case2

![Moonlit: matched strength-one samples, case2](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/unit-alpha-moonlit-case2.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/moonlit/case2/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/moonlit/case2/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/moonlit/case2/off.png)

<details><summary>Prompt and seed</summary>

masterpiece, best quality, safe, solo, 1girl, mature female, adult woman age 35, tan skin, medium brown skin, long straight slate-blue hair, hazel eyes, neutral expression, closed mouth, looking at viewer, wearing a tobacco-brown coat and black skirt, long sleeves, plain fabric, sitting upright on a plain wooden chair, facing viewer, feet flat on floor, hands resting in lap, full body, entire figure in frame, eye-level camera, in a wood-paneled room, anime illustration, neutral diffuse illumination, moderate shadow contrast

Seed: `29001`.

</details>

### Moonlit · case3

![Moonlit: matched strength-one samples, case3](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/unit-alpha-moonlit-case3.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/moonlit/case3/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/moonlit/case3/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/moonlit/case3/off.png)

<details><summary>Prompt and seed</summary>

1boy, male focus, mature male, adult man age 35, light skin, short curly red hair, blue eyes, neutral expression, closed mouth, looking at viewer, wearing a cream cable-knit sweater and olive trousers, long sleeves, plain fabric, standing upright, facing viewer, both hands on hips, cowboy shot, thighs in frame, eye-level camera, in an unadorned stone corridor with bare stone walls

Seed: `29001`.

</details>

### Candlelit · case0

![Candlelit: matched strength-one samples, case0](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/unit-alpha-candlelit-case0.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/candlelit/case0/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/candlelit/case0/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/candlelit/case0/off.png)

<details><summary>Prompt and seed</summary>

masterpiece, best quality, safe, solo, 1girl, mature female, adult woman age 35, tan skin, medium brown skin, long straight slate-blue hair, hazel eyes, neutral expression, closed mouth, looking at viewer, wearing a tobacco-brown coat and black skirt, long sleeves, plain fabric, standing upright, facing viewer, arms at sides, upper body, waist-up view, eye-level camera, in an unadorned stone corridor with bare stone walls, anime illustration, neutral diffuse illumination, moderate shadow contrast

Seed: `29001`.

</details>

### Candlelit · case1

![Candlelit: matched strength-one samples, case1](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/unit-alpha-candlelit-case1.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/candlelit/case1/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/candlelit/case1/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/candlelit/case1/off.png)

<details><summary>Prompt and seed</summary>

masterpiece, best quality, safe, solo, 1girl, mature female, adult woman age 35, dark skin, deep brown skin, short silver coils, brown eyes, neutral expression, closed mouth, looking at viewer, wearing a jade high-neck blouse and charcoal trousers, long sleeves, plain fabric, facing viewer, head upright, portrait, head and shoulders, eye-level camera, in a quiet courtyard, anime illustration, neutral diffuse illumination, moderate shadow contrast

Seed: `29001`.

</details>

### Candlelit · case2

![Candlelit: matched strength-one samples, case2](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/unit-alpha-candlelit-case2.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/candlelit/case2/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/candlelit/case2/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/candlelit/case2/off.png)

<details><summary>Prompt and seed</summary>

masterpiece, best quality, safe, solo, 1girl, mature female, adult woman age 35, tan skin, medium brown skin, long straight slate-blue hair, hazel eyes, neutral expression, closed mouth, looking at viewer, wearing a tobacco-brown coat and black skirt, long sleeves, plain fabric, sitting upright on a plain wooden chair, facing viewer, feet flat on floor, hands resting in lap, full body, entire figure in frame, eye-level camera, in a wood-paneled room, anime illustration, neutral diffuse illumination, moderate shadow contrast

Seed: `29001`.

</details>

### Candlelit · case3

![Candlelit: matched strength-one samples, case3](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/unit-alpha-candlelit-case3.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/candlelit/case3/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/candlelit/case3/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/unit-alpha/candlelit/case3/off.png)

<details><summary>Prompt and seed</summary>

1boy, male focus, mature male, adult man age 35, light skin, short curly red hair, blue eyes, neutral expression, closed mouth, looking at viewer, wearing a cream cable-knit sweater and olive trousers, long sleeves, plain fabric, standing upright, facing viewer, both hands on hips, cowboy shot, thighs in frame, eye-level camera, in an unadorned stone corridor with bare stone walls

Seed: `29001`.

</details>

### Dusk · case1

![Dusk: matched strength-one samples, case1](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/assets/expanded-v1-dusk-case1.jpg)

Full resolution: [Particle](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/expanded-v1/dusk/case1/particles.png) · [Distill](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/expanded-v1/dusk/case1/lora.png) · [Off](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/samples/expanded-v1/dusk/case1/off.png)

<details><summary>Prompt and seed</summary>

1boy, male focus, mature male, adult man age 35, light skin, short curly red hair, blue eyes, neutral expression, closed mouth, looking at viewer, wearing a cream cable-knit sweater and olive trousers, long sleeves, plain fabric, standing upright, facing viewer, both hands on hips, cowboy shot, thighs in frame, eye-level camera, in an unadorned stone corridor with bare stone walls

Seed: `29001`.

</details>

</details>

These are development examples, not a final-test benchmark. Strength 1 is the calibrated default; higher settings extrapolate and can change pose, clothing, framing or appearance.

<a id="comfyui"></a>

## Get the adapters

| Slider | Original particles | Distilled LoRA for ComfyUI | Distilled LoRA for native runtime |
|---|---|---|---|
| Bad Intent | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/weights/bad-intent-balanced-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/distilled/comfyui/bad-intent-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/distilled/native/bad-intent-unit-alpha.safetensors?download=true) |
| Final Form | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/weights/final-form-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/distilled/comfyui/final-form-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/distilled/native/final-form-unit-alpha.safetensors?download=true) |
| Afterimage | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/weights/afterimage-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/distilled/comfyui/afterimage-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/distilled/native/afterimage-unit-alpha.safetensors?download=true) |
| Moonlit | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/weights/moonlit-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/distilled/comfyui/moonlit-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/distilled/native/moonlit-unit-alpha.safetensors?download=true) |
| Candlelit | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/weights/candlelit-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/distilled/comfyui/candlelit-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/distilled/native/candlelit-unit-alpha.safetensors?download=true) |
| Dusk | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/weights/dusk-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/distilled/comfyui/dusk-unit-alpha.safetensors?download=true) | [Download](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/distilled/native/dusk-unit-alpha.safetensors?download=true) |

**Particles:** use the [ComfyUI particle plugin](https://github.com/HyperGAN/anima-particle-sliders#comfyui) at strength **1.0**. Update the plugin for embedded-alpha files. [Published release ZIP](https://huggingface.co/ntc-ai/anima-particle-sliders/resolve/main/comfyui/anima-particle-sliders.zip?download=true) · [Current setup](https://github.com/HyperGAN/anima-particle-sliders/blob/main/COMFYUI.md).

**Distilled LoRAs:** use standard **Load LoRA**, **MODEL strength 1.0, CLIP strength 0**. No particle plugin is needed.

| Slider | Particle alpha | Distill alpha | Rank |
|---|---:|---:|---:|
| Bad Intent | 12 | 24 | 8 |
| Final Form | 12 | 24 | 8 |
| Afterimage | 8 | 16 | 8 |
| Moonlit | 23.08072422 | 23.08072422 | 8 |
| Candlelit | 16 | 16 | 8 |
| Dusk | 32 | 96 | 8 |

Calibration is embedded in the files; do not add an external gain. Bad Intent’s old alpha-8 LoRA needs strength 3 for the same operation as the new alpha-24 file at strength 1. Lighting LoRAs carry the same alpha gain as their calibrated particle teacher; this does not claim a new fit or exact image equivalence.

[Source and reproduction](https://github.com/HyperGAN/anima-particle-sliders) · [Catalog](https://huggingface.co/ntc-ai/anima-particle-sliders/blob/main/catalog.json) · [File hashes](https://huggingface.co/ntc-ai/anima-particle-sliders/blob/main/release-manifest.json) · [Distillation and alpha audit](DISTILLATION.md).

The reusable algorithms come from the [pinned particle-sliders core](https://github.com/HyperGAN/particle-sliders/tree/8648327d94919549e57a06978dad1c800f3995f9/packages/particle-sliders-core). Fresh native Vibe training uses the `particle-joint2-r16-v1` winner from the core's `joint2` module: a shared-net rank-16 generator (one shared width-384 mixing net, one 256×4 particle bank) and the antisymmetrized, mean-pooled joint2 critic, with ParticleGAN’s Unified v22 backend and sigma 0.15. Studies bound to the retired `particle-joint-1600-v1` soft-min critic rebuild it through `joint_softmin_formulation()`. The published weights were trained under the earlier `gmix` stamp (provisional `particle-gmix-1600-v2`) and used noise hold 1.0; the stamp hold ratio is 1.3.

<details><summary>Historical exports and examples</summary>

The original alpha-8 exports and their samples remain available for reproduction. Their strength numbers use the original scale and do not describe the new calibrated files. The catalog’s `archived_release` entries retain the original paths.

[Original lighting/Bad Intent particle samples](https://huggingface.co/ntc-ai/anima-particle-sliders/tree/main/samples) · [Original distill samples](https://huggingface.co/ntc-ai/anima-particle-sliders/tree/main/distilled/samples).

Original, uncalibrated projection-relative fitting MSE: Bad Intent 0.005434, Moonlit 0.007559, Candlelit 0.020457. These local diagnostics are not image-quality scores and do not measure the calibrated complete-denoiser edit.

</details>

## How the sliders learn

These are nonlinear attention adapters for **Anima Turbo v1.1**. The base diffusion transformer, text encoders, text conditioner, and VAE stay frozen. Bad Intent, Candlelit and Moonlit each have their own adapter, critic, and learned particle cloud. Bad Intent uses the same game with a broader psychological-horror target: expression, pose and framing may change as well as atmosphere. Its internal training identifier remains `uncanny`.

### The particle branch

Every self-attention and cross-attention Q, K, V, and output projection receives an additive branch: 224 projections across 28 transformer blocks. For a projection input \\(x\\), define

$$
u = W_{\mathrm{down}}x,\qquad q=R(u),\qquad a=\operatorname{softmax}\left(\frac{qP^\top}{\sqrt{4}}\right),\qquad z=aP.
$$

Here \\(W_{\mathrm{down}}\\) maps into rank 8, \\(P\in\mathbb R^{128\times4}\\) is the shared particle cloud, and \\(R\\) is a per-projection MLP of width 16. The branch MLP \\(F\\) has width 48. All hidden activations are LeakyReLU with slope 0.2; both MLPs have three hidden linear layers and a final output layer. The projection becomes

$$
y = W_0x + s\,W_{\mathrm{up}}F([u,z]).
$$

The up matrix maps rank 8 back to the projection output width and starts at zero. The same soft routing runs during training and inference. Strength \\(s=0\\) bypasses the branch exactly. Training uses \\(s=1\\); the historical gallery included extrapolation through \\(s=5\\). Calibrated inference additionally multiplies the branch by its stored alpha/rank; the current gallery uses nominal strength 1. No training weights or losses change. For multiple sliders the deltas sum on the same input. Studio normalizes nonnegative mix proportions as \\(s_j=E m_j/\sum_k m_k\\).

An ordinary LoRA has a linear branch \\(BAx\\). The routed particle branch is nonlinear, so its full behavior cannot be merged into a fixed weight matrix. The [distilled LoRAs](DISTILLATION.md) are fitted approximations.

Anima routed merges calibrate the saved adapter against the visible effects of
the original rack on two matched seeds. With `NANOGPT_API_KEY` configured, the
merge tests strengths from 0.25 to 2 with a bounded refinement around the leaders.
The selected multiplier is folded into the checkpoint, so playback at strength
1 uses the calibrated setting. The checkpoint records the trials and whether a
usable alpha was measured. When the judge cannot qualify a result, the checkpoint
keeps the fitted scale and records the search outcome.

### Paired frozen targets

For each matched neutral/positive prompt pair and seed, generate both frozen trajectories from the same initial noise. At every one of the ten sampling positions on **both** paths, evaluate the neutral and positive frozen velocities at that same latent state. No spatial pooling is used.

Let \\(v_0(z,t,c_n)\\) and \\(v_0(z,t,c_p)\\) be those frozen velocities. Let \\(v_\theta(z,t,c_n)\\) be the adapted neutral prediction. The desired and student edits are

$$
\Delta_T=v_0(z,t,c_p)-v_0(z,t,c_n),\qquad
\Delta_S=v_\theta(z,t,c_n)-v_0(z,t,c_n).
$$

The normalized residual is

$$
e_t=\frac{\Delta_S-\Delta_T}{S_t}
=\frac{v_\theta(z,t,c_n)-v_0(z,t,c_p)}{S_t}.
$$

Each \\(S_t\\) is fitted only on training targets. First compute the per-coordinate sample standard deviation of \\(\Delta_T\\), floored at \\(10^{-4}\\). Multiply that scale by the median per-row RMS of the normalized edits, so their median RMS becomes one. Development data never fits normalization.

### The paired-error game

Use the same Gaussian noise vector for real and fake within a pair:

$$
x_r=\sigma_t(k)\epsilon,\qquad x_f=\sigma_t(k)\epsilon+e_t,\qquad \epsilon\sim\mathcal N(0,I).
$$

The critic is the pinned global-mix network: a projection of the full velocity residual into eight width-48 tokens, one attention layer with four heads, and output score \\(8\tanh(\cdot/8)\\). Separate saved streams choose the D/G rows and noise.

$$
L_D=\mathbb E\,\operatorname{softplus}(D(x_f)-D(x_r))+L_{\mathrm{cap}},\qquad
L_G=\mathbb E\,\operatorname{softplus}(D(x_r)-D(x_f))+L_{\mathrm{VIC}}.
$$

Every fourth update the critic receives the exact autograd gradient cap, with lazy multiplier four:

$$
L_{\mathrm{cap}}=\frac{4}{2}\mathbb E\left[
\max(0,\|\nabla D(x_r)\|_2-1)^2+
\max(0,\|\nabla D(x_f)\|_2-1)^2\right].
$$

Other updates have zero cap loss. VIC acts on a random 64-particle subset: mean \\(\max(0,1-\sqrt{\operatorname{Var}(P_j)+10^{-4}})\\) plus the squared off-diagonal sample covariance sum divided by particle dimension four. Both regularizer coefficients are one. There is no reconstruction or perceptual auxiliary loss in the particle training game.

Noise follows the shared stamp. It starts at \\(\\max(\\mathrm{edit\\ RMS}/0.28, 0.03)\\) and decays geometrically toward 0.03 over 1,600 updates. The hold is \\(\\mathrm{edit\\ RMS}\\times 1.3\\) (`noise_hold_ratio`). Update \\(k\\) uses schedule index \\(k-1\\). The pilot keeps the same horizon.

The published Anima weights were trained with an absolute noise hold of 1.0. That published schedule disagrees with the stamp's `noise_hold_ratio` of 1.3. New training uses the stamp. This repository does not keep a separate noise schedule. Generator learning rate \\(2\\times10^{-5}\\) remains an Anima model surface.

### Historical released recipe and evidence

| Setting | Value |
|---|---|
| Checkpoint | EMA after 1,600 updates, seed 7 |
| Adam learning rates | Generator \\(2\times10^{-5}\\); critic \\(9\times10^{-4}\\); particles \\(6\times10^{-3}\\) |
| Adam betas / decay | \\((0,0.999)\\) / zero |
| Effective batch / microbatch | 8 / 1 |
| EMA decay | 0.995 |
| Training resolution | 512 × 512 |
| Public samples | 768 × 768, 10 Euler steps, CFG 1, scheduler shift 3 |
| Per slider training data | 24 paired prompt rows × 16 seeds; both trajectories × 10 positions |

The original adult character catalog separates 12 training characters, four development characters, and eight final-test characters. Six definitions train each slider; two extra paraphrases are held out. Candlelit and Moonlit edit lighting; Bad Intent uses expression, pose, framing and atmosphere definitions. The public gallery uses development cases, including a bare prompt, and is not a final-test benchmark.

These are final-budget experimental checkpoints. They were not selected as the best checkpoint by perceptual quality. Strengths above one extrapolate beyond training and can change clothing, pose, setting, or composition. The measured 1,600-update runs did not establish convergence. Training traces, normalization provenance, checkpoint hashes, and development measurements accompany the weights.

### Historical shared algorithm implementation

This section describes the released gmix cohort. `core-legacy.lock.json` is its preserved
core0.3.0 record, not the current packaged lifecycle dependency. The current
historical source product and installer are preserved in the archived checkout.
See [installation cohorts](INSTALL-COHORTS.md) for the separate HNDL prerelease.

Routing, the global-mix critic, paired losses, the particle regularizer, the noise schedule, and the ordinary-LoRA solver live in [particle-sliders-core](https://github.com/HyperGAN/particle-sliders/tree/a119ca1ecd3d5d6c437065839d22739b04f2f4d8/packages/particle-sliders-core). `requirements-legacy.txt` pins commit `a119ca1ecd3d5d6c437065839d22739b04f2f4d8`. Training imports `winning_formulation` and calls `require()` on the training config after setting generator learning rate \\(2\\times10^{-5}\\). Architecture is `gmix`. The formulation overlay is provisional `particle-gmix-1600-v2` until ParticleGAN #38 crowns a full-board winner.

Anima keeps the Hub id `ntc-ai/anima-particle-sliders`, the Comfy class in `comfy_particle.py`, the Candlelit and Moonlit surfaces, and the published sample cards. `core-legacy.lock.json` records this pin. It does not treat file hashes from the retired `mikkel/sliders-conceptmod` `concept-slider-core` package as the source of truth. Runtime identity hashes `particle_sliders.reference`. Published checkpoints still record the earlier runtime hash in `configs/anima/released-identity.json`; loaders accept that historical identity when the converted model matches. [Winning formulation](https://github.com/HyperGAN/particle-sliders/blob/a119ca1ecd3d5d6c437065839d22739b04f2f4d8/docs/winning-formulation.md).

## License

The adapters are derivatives of [CircleStone Anima](https://huggingface.co/circlestone-labs/Anima) and are distributed under the [CircleStone Labs Non-Commercial License](ANIMA-LICENSE.md). Rights are granted directly by CircleStone Labs LLC. See [NOTICE](NOTICE). Independently authored source code is MIT; vendored reference code retains its included license. This is an independent ntc-ai release.

Earlier training environments, packaging checks and LR reproduction scripts remain available in the [archived source](https://github.com/HyperGAN/anima-particle-sliders/tree/791a80a4f38a9b8cb096d719b6758a79325bd7d2).

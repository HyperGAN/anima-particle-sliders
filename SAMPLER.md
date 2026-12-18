# Sample and merge Anima sliders (shared core)

This package registers one sampler per sliders.ntcai.xyz Anima model with the
shared `particle_sliders.sampling` core, so the CLI, HTTP, MCP, ComfyUI and
the site render a slider the same way.

| Model ID | Base | Notes |
| --- | --- | --- |
| `anima-2b` | Anima Turbo v1.1 | 10 Euler steps, CFG 1 |
| `anima-2b-non-turbo` | prepared non-Turbo checkpoint | its locked profile; sliders on the conditional branch only |
| `anima-2b-gmix`, `anima-2b-v2`, `anima-2b-paired-candidate` | Turbo v1.1 comparison arms | need the arm's product checkout on `PYTHONPATH` |

```bash
pip install ".[native-field]"              # pulls the shared core (pinned commit)
export ANIMA_TURBO_MODEL_DIR=/path/to/prepared/turbo   # ANIMA_NON_TURBO_MODEL_DIR for non-Turbo
particle-slider-sampler describe anima-2b
particle-slider-sampler sample anima-2b --prompt "a fox in snow" --seed 7 \
    --slider ./happy.safetensors:0.8 --slider sl_0123…:-0.5 --option width=768 --option height=768
particle-slider-sampler merge anima-2b ./happy.safetensors:1 ./light.safetensors:0.5 --output mix.safetensors
particle-slider-sampler serve --model anima-2b       # JSON over HTTP
particle-slider-sampler mcp --model anima-2b         # MCP for agents
```

Options: `width`, `height` (multiples of 16, default 512), `steps` (Turbo 10;
non-Turbo must equal its profile), `format` (`png` or `webp`). There is no
negative prompt.

## How it renders

`anima_particle_sliders/sampler.py` loads the pinned house runtime once, admits
each slider with `lumen_studio.particle_merge.load_for_runtime` (the identity
gate), keeps up to 12 sliders resident (`ANIMA_MAX_RESIDENT_SLIDERS`) and
renders inside the routed Mixer's `scales({slider: dose})`. The Mixer is
additive, so several joint2 sliders render in one native pass. Strength 0 is
the exact base.

Each file's `anima` header is checked first (`anima_particle_sliders/header.py`):
format, recorded base model, the `particle-joint2-r16-v1` shared-net
architecture for joint2 files, and every attention projection in native order.
A rack of two or more older routed (non-joint2) sliders on `anima-2b` is
refused, as in the site's ComfyUI loader: those need a fitted merge. The non-Turbo
model and the comparison arms render any rack directly, as the site does.

## Dose

`dose = strength × alpha`, the core rule, with alpha from the file's `anima`
record. Anima exports record no `alpha_detail` today, so they serve at alpha
1.0 with an `UncalibratedWarning`: the same raw weight sliders.ntcai.xyz sends
to the Mixer. Use the slider page's strength.

## Merge

Merges are exact (`particle-slider-native-union-v1`): the original files and
their weights, losslessly. Rendering a union expands it back into the rack, so
it samples exactly like the sliders it came from. Every leaf must share one
cohort (model ID, base, format, architecture, targets); arms never mix.

## ComfyUI

Install the core and this package into ComfyUI's Python and add the core's
`comfyui` nodes. **Particle Slider Apply** calls `comfy_attach`, which patches a
ComfyUI Anima `MODEL` the way the site's pLoRA loader does: clone-local hooks
for each call, the Studio Mixer, RMSNorm eps 1e-5 during the call, nothing
written to the original model. The native-node instructions in
[COMFYUI.md](COMFYUI.md) still apply.

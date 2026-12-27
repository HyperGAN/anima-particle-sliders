# Anima installation cohorts

The native-field, joint and Cycle 28 profiles pin [Particle Sliders core 0.20.1](https://github.com/HyperGAN/particle-sliders/tree/8648327d94919549e57a06978dad1c800f3995f9/packages/particle-sliders-core)
and [HyperGAN 2.10.1](https://github.com/HyperGAN/HyperGAN/commit/c667a8eb5d4be43484be6c519d378f53c1d8f1ac).
The HyperGAN revision pinned by core is `v2.10.1`.
Keep the exact revision for source verification. HyperGAN supplies
`AcceptedSyncGoal` for bounded federated training.

HyperGAN's `train` extra accepts ParticleGAN `>=0.20.1,<0.21`. Pass
`-c configs/anima/backend-constraints.txt` to select ParticleGAN 0.20.1
Unified v22. The native CUDA lock selects PyTorch 2.13.0+cu126,
torchvision 0.28.0+cu126, HNDL 0.19.1 and FoldliteDB 0.6.0.
The independent [HNDL candidate](HNDL-CANDIDATE.md) uses HNDL 0.10.0 in
a separate environment. See the [default lifecycle](LIFECYCLE.md) for
direct training.

The [current ComfyUI installation](COMFYUI.md) and fresh plugin ZIP builds use
the same core and HyperGAN revisions as the native-field lifecycle.

The published ComfyUI release bundle retains its recorded inference
dependencies. Use the [previous installation guide](https://github.com/HyperGAN/anima-particle-sliders/blob/791a80a4f38a9b8cb096d719b6758a79325bd7d2/INSTALL-COHORTS.md) and the
exact source checkout it identifies to reproduce older training or release packets.

## Native Vibe training

Fresh Turbo and non-Turbo studies use the `particle-joint2-r16-v1` winner
with a shared-net rank-16 generator and the Joint2 critic. Studies already
bound to `particle-joint-1600-v1` keep its soft-min critic.

Fresh runs apply [ExportV2](VIBE.md#exportv2-for-fresh-training) to a separate
copy of the final checkpoint before searching the native scalar. Both the
ordinary rank-8 student and verification use that teacher and its selected
gain. The original optimizer checkpoint and FULL remain available for
continuation. The release receipt records whether the correction passed its
checks or left the teacher unchanged.

Install the native runtime, [Vibe 0.5.0](https://github.com/HyperGAN/particle-sliders/tree/6a11333fa8a07b7438434d629e99a8b440c41286/packages/particle-sliders-vibe)
and the pinned joint cohort together. From the repository root, run these
commands in a fresh Python 3.13 environment on each GPU worker.

```sh
python -m pip install -c configs/anima/backend-constraints.txt --extra-index-url https://download.pytorch.org/whl/cu126 -r configs/anima/requirements-vibe.lock
python -m pip install -c configs/anima/backend-constraints.txt ".[native,vibe,joint]"
python -c 'from lumen_studio.core_source import verify_joint_core; print(verify_joint_core())'
```

Keep the Git URLs and revisions in the installer. Anima checks the installed
core and HyperGAN sources against `lumen_studio/engine-source.json`. HyperGAN
checks the numerical backend version and source digest. An editable checkout
shadowing either pinned distribution fails admission.

## Resuming an earlier run

Studio records the formulation on every new job. For FULL resume, scoped
RAW loading and teacher cache reuse, restore the original checkout and its
recorded environment. There is no FULL or cache migration to Unified v22.
To train with the new engine, start in a fresh output directory.

- [Anima 0.5.0 with Export V2 and Vibe 0.4.0](https://github.com/HyperGAN/anima-particle-sliders/tree/5d60cf9c23a221fba6ea3ccd4409dfbe7d840910) predates paired teacher review. Use its [pinned Vibe requirements](https://github.com/HyperGAN/anima-particle-sliders/blob/5d60cf9c23a221fba6ea3ccd4409dfbe7d840910/configs/anima/requirements-vibe.lock) for those runs.
- [ParticleGAN 0.20.1 before ExportV2](https://github.com/HyperGAN/anima-particle-sliders/tree/5833e1372235dba8563cadd0b336025978349dd7) uses its own [pinned requirements](https://github.com/HyperGAN/anima-particle-sliders/blob/5833e1372235dba8563cadd0b336025978349dd7/configs/anima/requirements.lock). The unchanged package version alone cannot identify that runtime.
- [ParticleGAN 0.19.1 Unified v21](https://github.com/HyperGAN/anima-particle-sliders/tree/49673d67104f4dcad60cf0ed3b5be4b8b0ebd71d) uses core 0.19.1 and [HyperGAN 7eb783bb](https://github.com/HyperGAN/HyperGAN/commit/7eb783bbb8ee7c4ef83732328edc923f4fac8015).
- [ParticleGAN 0.18.1 Unified v20](https://github.com/HyperGAN/anima-particle-sliders/tree/0e56976ed66e6c04fda3f55bf06a1f44c5def194) uses core 0.18.1 and [HyperGAN 872f00cf](https://github.com/HyperGAN/HyperGAN/commit/872f00cf5535280c3eb54c18cd1ba1f2b01f1922).
- [ParticleGAN 0.18.0](https://github.com/HyperGAN/anima-particle-sliders/blob/46bbe458621174990b175795e1ecdb0fca8d5de6/configs/anima/requirements.lock) has its own HyperGAN lock.
- [ParticleGAN 0.17.0 Unified v17](https://github.com/HyperGAN/anima-particle-sliders/tree/edd773030640205522bba7084bafa71dee1e3576) uses the separate `hypergan[joint2]` environment.
- [ParticleGAN 0.16.x](https://github.com/HyperGAN/anima-particle-sliders/tree/721a4dcbe57800e31f71b39d5d65275033275da3) uses 0.16.0 for native-field and 0.16.2 for joint and Cycle 28.

Each study checks the saved formulation before constructing an optimizer.

## Forward inference with earlier exports

Studio rack inference also admits the portable Anima Turbo RAW identities with
matching projections in the [joint2 replay receipt](configs/anima/rack-inference-joint2.json).
With identical model weights, the [HyperGAN replay receipt](configs/anima/hypergan-replay.json)
allows forward RAW inference from the original Joint2 environment and the
listed HyperGAN training locks, including the pre-ExportV2 0.20.1 environment
and the 0.18.1 environment. Each format
retains its rack checks.

We compared synthetic nonzero Joint2, dperpos and routed adapters
from [the 0.17 checkout](https://github.com/HyperGAN/anima-particle-sliders/tree/132feca95cb57ca365eb186ccccfb4205fd3936c),
[the first 0.18 checkout](https://github.com/HyperGAN/anima-particle-sliders/tree/813997cfcd13c240b384e4139856000146cba8e5)
and [the previous 0.18 checkout](https://github.com/HyperGAN/anima-particle-sliders/tree/05fcc643c1586693a0bbf121e20e4d9118fca079).
All 18 CPU mixer outputs matched exactly for the Turbo and non-Turbo identities
on a small test transformer. We also replayed the six exports from
[the last 0.18.0 checkout](https://github.com/HyperGAN/anima-particle-sliders/tree/46bbe458621174990b175795e1ecdb0fca8d5de6)
on 0.18.1. Each produced the same output on seven FP32 inputs. These checks
cover adapter inference only.

Prepared Turbo v1.1 weights from the listed environments can keep their
original conversion receipt. Preflight still verifies the pinned manifest,
tokenizers and all model files. Training records the active environment.

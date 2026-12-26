# Anima installation cohorts

This compatibility branch supplies the Anima library for standalone Nova
on ParticleGAN 0.18.1. It updates the dependency locks and keeps the
existing model and adapter readers.

The native-field, joint and Cycle 28 profiles use [HyperGAN 872f00cf](https://github.com/HyperGAN/HyperGAN/commit/872f00cf5535280c3eb54c18cd1ba1f2b01f1922).
Its `train` extra requires ParticleGAN 0.18.1 or later below 0.19. The source lock requires
0.18.1 Unified v20. Pass `-c configs/anima/backend-constraints.txt` when
installing the current native training stack so that a fresh resolver selects
the tested release. HyperGAN supplies the dependency. The runtime lock
selects HNDL 0.19.1 and FoldliteDB 0.6.0. HyperGAN exports
`AcceptedSyncGoal` for bounded federated training. Install the matching
[core 0fcc428a](https://github.com/HyperGAN/particle-sliders/tree/0fcc428add5f94378cf57e7170c682d20b814b50/packages/particle-sliders-core)
alongside it. Check the exact Git revisions and keep the
[previous HyperGAN lock](https://github.com/HyperGAN/anima-particle-sliders/blob/138b3ca3b226085a69145e8c5ea33e089d7aa397/configs/anima/requirements.lock)
and the recorded training checkout in a separate environment for existing fits.

Use the [earlier checkout](https://github.com/HyperGAN/anima-particle-sliders/tree/edd773030640205522bba7084bafa71dee1e3576)
and its separate `hypergan[joint2]` environment for 0.17.0 Unified v17 runs. GPU workers running phrase
training install the `vibe` extra with `configs/anima/requirements-vibe.lock`
(PyTorch cu126 wheel index). The independent HNDL candidate pins HNDL 0.10.0.
See the [default lifecycle](LIFECYCLE.md) and [optional HNDL build](HNDL-CANDIDATE.md)
for installation in separate environments.

The [current ComfyUI installation](COMFYUI.md) and fresh plugin ZIP builds use
the same core and HyperGAN revisions as the native-field lifecycle.

The published ComfyUI release bundle retains its recorded inference
dependencies. Use the [previous installation guide](https://github.com/HyperGAN/anima-particle-sliders/blob/791a80a4f38a9b8cb096d719b6758a79325bd7d2/INSTALL-COHORTS.md) and the
exact source checkout it identifies to reproduce older training or release packets.

## Native Vibe training

Fresh Turbo and non-Turbo studies use the `particle-joint2-r16-v1` winner:
the shared-net rank-16 generator and the joint2 critic. Studies already bound to
`particle-joint-1600-v1` keep its soft-min critic on the same core.
Install the native runtime, Vibe support, and the pinned joint cohort together.

```sh
python -m pip install -c configs/anima/backend-constraints.txt --extra-index-url https://download.pytorch.org/whl/cu126 -r configs/anima/requirements-vibe.lock
python -m pip install -c configs/anima/backend-constraints.txt ".[native,vibe,joint]"
python -c 'from lumen_studio.core_source import verify_joint_core; print(verify_joint_core())'
```

Keep the Git URLs and revisions in the installer. Anima checks the installed
core and HyperGAN sources against `lumen_studio/engine-source.json`. HyperGAN
checks the numerical backend version and source digest. An editable checkout
shadowing either pinned distribution fails admission.

Studio records the formulation on every new job. For exact continuation of a
saved job, use the source and environment recorded with it. The [previous
checkout](https://github.com/HyperGAN/anima-particle-sliders/tree/721a4dcbe57800e31f71b39d5d65275033275da3)
includes native-field with ParticleGAN 0.16.0 and joint and Cycle 28 with
ParticleGAN 0.16.2. Each study checks the saved formulation before constructing
an optimizer.

Studio rack inference also admits the portable Anima Turbo RAW identities with
matching projections in the [joint2 replay receipt](configs/anima/rack-inference-joint2.json).
The [HyperGAN replay receipt](configs/anima/hypergan-replay.json) covers forward
RAW inference from the original Joint2 environment and the five previous
HyperGAN training locks on identical model weights. Each format retains its
rack checks. We compared synthetic nonzero Joint2, dperpos and routed adapters
from [the 0.17 checkout](https://github.com/HyperGAN/anima-particle-sliders/tree/132feca95cb57ca365eb186ccccfb4205fd3936c),
[the first 0.18 checkout](https://github.com/HyperGAN/anima-particle-sliders/tree/813997cfcd13c240b384e4139856000146cba8e5)
and [the previous 0.18 checkout](https://github.com/HyperGAN/anima-particle-sliders/tree/05fcc643c1586693a0bbf121e20e4d9118fca079).
All 18 CPU mixer outputs matched exactly for the Turbo and non-Turbo identities
on a small test transformer. We also replayed the six exports from
[the last 0.18.0 checkout](https://github.com/HyperGAN/anima-particle-sliders/tree/46bbe458621174990b175795e1ecdb0fca8d5de6)
on 0.18.1. Each produced the same output on seven FP32 inputs.

For the Nova compatibility update we exported six synthetic nonzero RAWs
from [the prior 0.18.1 checkout](https://github.com/HyperGAN/anima-particle-sliders/tree/138b3ca3b226085a69145e8c5ea33e089d7aa397)
using Joint2, dperpos and routed adapters with Turbo and non-Turbo model
identities. All six reproduced the original CPU mixer outputs exactly at
strength 1 on seven FP32 inputs apiece. These checks cover adapter inference only.

Prepared Turbo v1.1 weights can keep their original conversion receipt from
any of the five previous HyperGAN locks. Preflight still verifies the pinned manifest,
tokenizers and all model files. Training records the active environment.
Use the recorded training checkout and lock for FULL resume, scoped RAW
loading and teacher cache reuse.

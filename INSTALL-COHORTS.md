# Anima installation cohorts

The native-field, joint and Cycle 28 profiles use [HyperGAN 872f00cf](https://github.com/HyperGAN/HyperGAN/commit/872f00cf5535280c3eb54c18cd1ba1f2b01f1922).
Its `train` extra requires ParticleGAN >=0.18.1,<0.19. Pin the tested
0.18.1 Unified v20 build with `-c configs/anima/backend-constraints.txt`.
The runtime lock selects HNDL 0.19.1 and FoldliteDB 0.6.0. Install the
matching [core 9e3a8986](https://github.com/HyperGAN/particle-sliders/tree/9e3a89867cf98109c0cc8e8ef7800449697bfdd9/packages/particle-sliders-core)
and [Vibe a4c21265](https://github.com/HyperGAN/particle-sliders/tree/a4c21265c572ebd41314856df26dfe5f902203f8/packages/particle-sliders-vibe)
from their exact Git revisions. HyperGAN still reports version 2.6.0.

Keep the original lock and training checkout in a separate environment
when resuming existing fits or using cached teachers. The
[previous lock](https://github.com/HyperGAN/anima-particle-sliders/blob/942feaacac852b3aa681134170d537bcbe90550b/configs/anima/requirements.lock)
and [earlier comparison lock](https://github.com/HyperGAN/anima-particle-sliders/blob/05fcc643c1586693a0bbf121e20e4d9118fca079/configs/anima/requirements.lock)
both used ParticleGAN 0.18.0 with different core and HyperGAN revisions.
Older RAWs can be loaded for inference with matching model bytes under
the [replay policy](configs/anima/hypergan-replay.json).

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

The [last 0.18.0 training checkout](https://github.com/HyperGAN/anima-particle-sliders/tree/46bbe458621174990b175795e1ecdb0fca8d5de6)
uses the same locked runtime as the previous installation above. Its six synthetic RAW
exports also passed the 0.18.1 inference replay recorded in the replay policy.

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
RAW inference from the original Joint2 environment and the four previous
HyperGAN training locks on identical model weights. Each format retains its
rack checks. The previous release compared synthetic nonzero Joint2, dperpos
and routed adapters from [Anima 132feca](https://github.com/HyperGAN/anima-particle-sliders/tree/132feca95cb57ca365eb186ccccfb4205fd3936c),
[813997c](https://github.com/HyperGAN/anima-particle-sliders/tree/813997cfcd13c240b384e4139856000146cba8e5)
and [05fcc643](https://github.com/HyperGAN/anima-particle-sliders/tree/05fcc643c1586693a0bbf121e20e4d9118fca079).
For ParticleGAN 0.18.1 we replayed all three formats from 05fcc643 and
[942feaac](https://github.com/HyperGAN/anima-particle-sliders/tree/942feaacac852b3aa681134170d537bcbe90550b).
All 12 CPU mixer outputs matched exactly for the Turbo and non-Turbo identities
on a small test transformer. This check covers adapters only.

Prepared Turbo v1.1 weights can keep their original conversion receipt from
any of the four previous HyperGAN locks. Preflight still verifies the pinned manifest,
tokenizers and all model files. Training records the active environment.
Use the recorded training checkout and lock for FULL resume, scoped RAW
loading and teacher cache reuse.

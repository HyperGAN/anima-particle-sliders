# Anima installation cohorts

The current native-field, joint and Cycle 28 profiles run ParticleGAN 0.17.0 with PyTorch 2.13 or later. Fresh training uses Unified v17. Their source install, native environment and release validator use the core revision in `core.lock.json`. GPU workers running phrase training install the `vibe` extra. The corresponding CUDA environment lock is `configs/anima/requirements-vibe.lock` (PyTorch cu126 wheel index). The independent HNDL candidate pins 0.11.1.
See the [default lifecycle](LIFECYCLE.md) and [optional HNDL build](HNDL-CANDIDATE.md)
for installation in separate environments.

The [current ComfyUI installation](COMFYUI.md) and fresh plugin ZIP builds use
the same core and ParticleGAN as the native-field lifecycle.

The published ComfyUI release bundle retains its recorded inference
dependencies. Use the [previous installation guide](https://github.com/HyperGAN/anima-particle-sliders/blob/791a80a4f38a9b8cb096d719b6758a79325bd7d2/INSTALL-COHORTS.md) and the
exact source checkout it identifies to reproduce older training or release packets.

## Native Vibe training

Fresh Turbo and non-Turbo studies use the `particle-joint2-r16-v1` winner:
the shared-net rank-16 generator and the joint2 critic. Studies already bound to
`particle-joint-1600-v1` keep its soft-min critic on the same core.
Install the native runtime, Vibe support, and the pinned joint cohort together.

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r configs/anima/requirements-vibe.lock
python -m pip install ".[native,vibe,joint]"
python -c 'from lumen_studio.core_source import verify_joint_core; print(verify_joint_core())'
```

Studio records the formulation on every new job. For exact continuation of a
saved job, use the source and environment recorded with it. The [previous
checkout](https://github.com/HyperGAN/anima-particle-sliders/tree/721a4dcbe57800e31f71b39d5d65275033275da3)
includes native-field with ParticleGAN 0.16.0 and joint and Cycle 28 with
ParticleGAN 0.16.2. Each study checks the saved formulation before constructing
an optimizer.

Studio rack inference also admits the portable Anima Turbo RAW identities with
matching projections in the [joint2 replay receipt](configs/anima/rack-inference-joint2.json).
The source-bound FULL and scoped RAW loaders use the recorded training checkout.

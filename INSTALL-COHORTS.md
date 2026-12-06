# Anima installation cohorts

The archived native-field lifecycle runs ParticleGAN 0.16.0 with PyTorch 2.13 or later. Fresh training uses Unified v17. Its source install, native environment and release validator use the core revision in `core.lock.json`. GPU workers running phrase training install the `vibe` extra. The corresponding CUDA environment lock is `configs/anima/requirements-vibe.lock` (PyTorch cu126 wheel index). The independent HNDL candidate pins 0.11.1.
See the [default lifecycle](LIFECYCLE.md) and [optional HNDL build](HNDL-CANDIDATE.md)
for installation in separate environments.

The [current ComfyUI installation](COMFYUI.md) and fresh plugin ZIP builds use
the same core and ParticleGAN as the native-field lifecycle.

The published ComfyUI release bundle retains its recorded inference
dependencies. Use the [previous installation guide](https://github.com/HyperGAN/anima-particle-sliders/blob/791a80a4f38a9b8cb096d719b6758a79325bd7d2/INSTALL-COHORTS.md) and the
exact source checkout it identifies to reproduce older training or release packets.

## Native Vibe training

Ordinary fresh Turbo and non-Turbo studies use the `anima-2b-v2` training formulation. In a fresh native environment, install the stock runtime and training extras together. The cycle28 extra pins both ParticleGAN and its matching shared core.

```sh
python -m pip install ".[native,vibe,cycle28]"
python -c 'from lumen_studio.core_source import verify_comparison_core; print(verify_comparison_core())'
```

The Studio profile sets `ANIMA_TRAINING_FORMULATION=anima-2b-v2` for new ordinary jobs. To resume a saved native-field study, use the original 0.16.0 environment and `ANIMA_TRAINING_FORMULATION=native-field-v1`. A run pins its formulation before the first fit, and a later request with a conflicting setting fails before constructing an optimizer. The explicit comparison targets keep their own recipes.

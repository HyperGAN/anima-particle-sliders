# Local federated Anima Turbo fits

This opt-in path distributes the **fit** in the native Turbo Joint2 Vibe workflow. One master prepares the teachers and targets, trains, chooses a strength and evaluates the result. Additional processes train on their own GPUs and send parameter deltas to the master. The ordinary fixed-step plan can finish on its master alone.

This pilot assumes mutually trusted processes on the same Linux host, running as one user with separate assigned devices and access to the same pinned model and target cache. Use the [current native Vibe training environment](INSTALL-COHORTS.md#native-vibe-training) on every device. The recipe is `particle-joint2-r16-v1`. Existing studies keep their recorded training stack.

## Check the primary training slot

From the checkout, probe a physical GPU index under the same service account and `ANIMA_GPU_LOCK_DIR` as the [training guard](research/post-training/guard.py).

```sh
PYTHONPATH=research/post-training python -B -c 'import guard; print(guard.preflight(0))'
```

The result includes `gpu`, `free_mib`, `host_available_mib` and a list of `blockers`. The probe briefly checks existing primary leases in launch order, releases them, then reads free GPU and host memory. It creates no lease files or job directory and starts no training. An empty list is a snapshot. The guard checks again at launch.

| Blocker | Meaning |
| --- | --- |
| `lease_busy` | Another process holds a primary training lease. |
| `lock_access` | The guard could not access the configured lease location. |
| `gpu_free_mib` | The device has less than 13 GiB free. |
| `host_available_mib` | Available host memory is below the smaller of 16 GiB and `ANIMA_WORKER_RAM_GIB` (default 24), plus `ANIMA_HOST_RESERVE_GIB` (default 2). |

Device discovery errors and invalid RAM settings raise an exception. The probe covers primary admission only. The supervisor checks auxiliary capacity and the prepared model separately.

## Supervisor contract

The default [Vibe fit](research/vibe-regime/regime.py) stays local when `ANIMA_FEDERATION_DIR` is absent. The supervisor can enable a fresh ordinary Turbo fit with the following environment on the master.

| Variable | Meaning |
| --- | --- |
| `ANIMA_FEDERATION_DIR` | Absolute path to a fresh, private directory owned by this user with permissions 0700. Create a different directory on every restart. |
| `ANIMA_FEDERATION_WORKERS` | Maximum admitted auxiliary processes, 0 through 64. The default is 7 for the quality-first goal and 8 otherwise. Zero exercises the federated master alone. The supervisor chooses the actual number. |
| `ANIMA_FEDERATION_WAIT_SECONDS` | Optional wait for the first queued worker round, 0 through 120 seconds. Defaults to zero. Primarily useful for short integration tests. |
| `ANIMA_FEDERATION_GOAL` | Optional. Select `quality-first-v1` for the bounded worker contribution requirement below. Omit to keep the fixed master budget. |

After `ready.json` appears, the supervisor may start an auxiliary with a worker-specific device assignment, a fresh allocation ID and an unused scratch path. The worker uses the verified model directory on the local host. Give it the training libraries and model files without any teacher, scoring or publishing credentials.

```sh
python -m lumen_studio.federated --directory "$CONTROL" --worker-id "$ALLOCATION" \
  --model "$MODEL" --scratch "$SCRATCH"
```

The private ready file contains a single-run secret and pinned loopback TLS address. Never log it, copy it to another host or publish it as progress. Auxiliary processes use the master’s target index, verify shard hashes and bind to the same model, sources, schedule and rates. Each has a distinct sampling seed derived from the study seed and allocation ID.

To drain an allocation, atomically replace `revoked.json` in the control directory with a JSON array containing all retired IDs, then stop and reap the worker. The master revokes the IDs before its next merge. Use a new ID for any replacement. The master removes `ready.json` after its last merge or on exit. The supervisor must also enforce lease expiry, stop children after a crash and clean the private control and scratch directories.

## Quality-first training

The target is one master plus seven auxiliary GPUs. A supervisor with this capacity can set the following values on the master alongside `ANIMA_FEDERATION_DIR`.

```sh
export ANIMA_FEDERATION_GOAL=quality-first-v1
export ANIMA_FEDERATION_WORKERS=7
export ANIMA_REGIME_UPDATES=144
```

The goal supplies a 144-step master budget if omitted. An explicit budget must agree. The master stops after the first committed update with **at least 112 master steps and 512 accepted worker syncs**. HyperGAN counts each merged delta once even if the worker trained multiple local steps. Rejected or queued syncs contribute nothing. The default optimizer schedule horizon stays at 1,024.

`target_steps` remains 144 in the federation status. Read `stop_reason` alongside it. A value of `target_met` permits calibration at the actual master step, including exactly 144 if the last update met the goal. The rate choice, strength search, held-out measurements, versioned result and slider record use that step. The original budget's rate choice remains available for recovery.

If the master reaches 144 with too few accepted syncs, `stop_reason` is `max_master_steps`. The master retains the final FULL and RAW. The Vibe driver reports insufficient participation and stops before search or publication. A completed fit alone does not authorize a release. Resume with the same goal and cap. An interrupted terminal observation can be recovered without another optimizer update. A completed miss cannot gain additional steps by resubmission.

## Progress and recovery

Read `status.json` for phase, target, master and effective steps, credited worker steps, queue depth, worker count and merge outcomes. Only the master advances the native cursor. Worker updates affect the shared generator, bank and critic once per accepted sync. Optimizer history, RNG and row exposure counters stay local to each process.

The [study loop](lumen_studio/study/training.py) records the matching HyperGAN checkpoint in its pending intent before publishing each FULL. A committed update's `federated` field contains the checkpoint, status and per-sync events. The native update and worker records include monotonic start, end and elapsed milliseconds. Worker durations include transfer and exclude time waiting in the master queue. Use these timings for diagnosis. Billing needs independent allocation and usage checks.

Resume the original study on a compatible master with its recorded inputs, rates, horizon, FULL, cursor and update receipts. Use a fresh control directory and keep federation enabled. The loader checks the master step, tensor contents and fit contract before rejoining workers. Each worker starts with fresh local history and adopts the master snapshot. A failed preview or auxiliary loss does not undo committed training.

Before publishing the native artifact, call `lumen_studio.federated.verify_native_raw(path, sha256=..., size_bytes=..., model_identity=...)` with the committed RAW pin and training model identity. This verifies the file bytes, scoped and engine records and initialization. It returns the completed step count, lineage and sidecar hashes. The publisher checks the recipe, strength and qualification separately.

## Compare fresh fits

Use one completed current Turbo Joint2 study as a read-only source. The [input helper](research/vibe-regime/federated_inputs.py) takes the prepared model's identity from `lumen_studio.provenance.model_identity`. Call `prepare(source, directory, model_identity)` once in a new private directory. It checks the actual training recipe, accepted teachers, target cache and held-out panels without rendering, training or contacting a judge. Preserve the source and the directory for the entire experiment. Rebuild incompatible inputs in their correct environment. Never edit an old model or cache identity to make it pass.

For each fresh output root call `bind(directory, root, model_identity)`. Pass the returned panels to `regime.run` with the same Vibe and decision provider. Use the recorded rates, update count and schedule horizon. Run native, then a master alone, then a master with one supervised worker. Leave the startup wait at zero. A caller can pass a context manager as `fit_context` to measure training including load of the worker, checkpointing and previews. The final strength search, confirmation, ranking and export happen after that context exits. Measure time through native reload separately.

Require matching initialization and final native versus solo tensors before starting a worker. A worker result needs a committed merge and a changed, reloadable RAW. A short fit can finish before the worker contributes. Keep that outcome in the report. Use `verify(directory, model_identity)` to check the input set again before accepting results.

## CPU verification

Run `python -m pytest -q tests/test_federated_fit.py tests/test_federated_inputs.py tests/test_scene_training_audit.py` with the pinned core and HyperGAN builds. The fixtures use a tiny random Cosmos transformer and synthetic target rows. They check frozen inputs and the fit timer, compare ordinary versus master-only state, start an independent worker over loopback TLS, check the reloaded adapter’s contribution through the native mixer, and resume with no workers. They also interrupt publication after FULL, check the committed counters, and reject a mismatched checkpoint or target index.

The test observes the mixer residual before bfloat16 rounding. One update can leave the rounded model output unchanged. Qualifying image quality, throughput and cost requires a separate full-model comparison.

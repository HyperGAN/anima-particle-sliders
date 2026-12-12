# Local federated Anima Turbo fits

This opt-in path distributes the **fit** in the native Turbo Joint2 Vibe workflow. One master prepares the teachers and targets, trains through the requested number of master updates, chooses a strength and evaluates the result. Additional processes train on their own GPUs and send parameter deltas to the master. The master can finish alone.

This pilot assumes mutually trusted processes on the same Linux host, running as one user with separate assigned devices and access to the same pinned model and target cache. Use the [current native Vibe training environment](INSTALL-COHORTS.md#native-vibe-training) on every device. The recipe is `particle-joint2-r16-v1`. Existing studies keep their recorded training stack.

## Supervisor contract

The default [Vibe fit](research/vibe-regime/regime.py) stays local when `ANIMA_FEDERATION_DIR` is absent. The supervisor can enable a fresh ordinary Turbo fit with the following environment on the master.

| Variable | Meaning |
| --- | --- |
| `ANIMA_FEDERATION_DIR` | Absolute path to a fresh, private directory owned by this user with permissions 0700. Create a different directory on every restart. |
| `ANIMA_FEDERATION_WORKERS` | Maximum admitted auxiliary processes, 0 through 64. The default is 8. Zero exercises the federated master alone. The supervisor chooses the actual number. |
| `ANIMA_FEDERATION_WAIT_SECONDS` | Optional wait for the first queued worker round, 0 through 120 seconds. Defaults to zero. Primarily useful for short integration tests. |

After `ready.json` appears, the supervisor may start an auxiliary with a worker-specific device assignment, a fresh allocation ID and an unused scratch path. The worker uses the verified model directory on the local host. Give it the training libraries and model files without any teacher, scoring or publishing credentials.

```sh
python -m lumen_studio.federated --directory "$CONTROL" --worker-id "$ALLOCATION" \
  --model "$MODEL" --scratch "$SCRATCH"
```

The private ready file contains a single-run secret and pinned loopback TLS address. Never log it, copy it to another host or publish it as progress. Auxiliary processes use the master’s target index, verify shard hashes and bind to the same model, sources, schedule and rates. Each has a distinct sampling seed derived from the study seed and allocation ID.

To drain an allocation, atomically replace `revoked.json` in the control directory with a JSON array containing all retired IDs, then stop and reap the worker. The master revokes the IDs before its next merge. Use a new ID for any replacement. The master removes `ready.json` after its last merge or on exit. The supervisor must also enforce lease expiry, stop children after a crash and clean the private control and scratch directories.

## Progress and recovery

Read `status.json` for phase, target, master and effective steps, credited worker steps, queue depth, worker count and merge outcomes. Only the master advances the native cursor. Worker updates affect the shared generator, bank and critic once per accepted sync. Optimizer history, RNG and row exposure counters stay local to each process.

The [study loop](lumen_studio/study/training.py) records the matching HyperGAN checkpoint in its pending intent before publishing each FULL. A committed update's `federated` field contains the checkpoint, status and per-sync events. The native update and worker records include monotonic start, end and elapsed milliseconds. Worker durations include transfer and exclude time waiting in the master queue. Use these timings for diagnosis. Billing needs independent allocation and usage checks.

Resume the original study on a compatible master with its recorded inputs, rates, horizon, FULL, cursor and update receipts. Use a fresh control directory and keep federation enabled. The loader checks the master step, tensor contents and fit contract before rejoining workers. Each worker starts with fresh local history and adopts the master snapshot. A failed preview or auxiliary loss does not undo committed training.

Before publishing the native artifact, call `lumen_studio.federated.verify_native_raw(path, sha256=..., size_bytes=..., model_identity=...)` with the committed RAW pin and training model identity. This verifies the file bytes, scoped and engine records and initialization. It returns the completed step count, lineage and sidecar hashes. The publisher checks the recipe, strength and qualification separately.

## CPU verification

Run `python -m pytest -q tests/test_federated_fit.py` with the pinned core and HyperGAN builds. The fixture uses a tiny random Cosmos transformer and synthetic target rows. It compares ordinary versus master-only state, starts an independent worker over loopback TLS, checks the reloaded adapter’s contribution through the native mixer, and resumes with no workers. It also interrupts publication after FULL, checks the committed counters, and rejects a mismatched checkpoint or target index.

The test observes the mixer residual before bfloat16 rounding. One update can leave the rounded model output unchanged. Qualifying image quality, throughput and cost requires a separate full-model comparison.

"""Small CPU Cosmos fixture. No pretrained weights, provider calls or GPUs."""
from copy import deepcopy
import json
import multiprocessing
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import load_file
import torch

from lumen_studio.contracts import atomic_json, digest
from lumen_studio.federated import SCHEMA, Federation, run_worker, verify_native_raw
from lumen_studio.study import training
from lumen_studio_scoped import open_inference
from lumen_studio_scoped.training import Checkpoint, _read_full, equal_state
from test_explicit_scoped import cache_fixture, runtime_fixture


RATES = dict(g=.00075, d=.009, particle=.03)


def _control(path, workers=0):
    path.mkdir(mode=0o700)
    return Federation(path, max_workers=workers, wait_seconds=45 if workers else 0)


def _fit(root, runtime, cache, steps, federation):
    outputs = SimpleNamespace(root=root, runtime=runtime)
    training.train(outputs, cache, {}, RATES, steps, "fit", schedule_horizon=4,
                   preview=lambda *_: [], federation=federation)
    cursor = json.loads((training.arm_path(root, RATES) / "cursor.json").read_text())
    raw = Checkpoint(**cursor["raw"])
    owner = open_inference(runtime, "finalform", raw=raw)
    try:
        assert owner.native_metadata["step"] == steps
        probe = cache[0]
        # Inspect the actual residual used by Mixer before rounding into a
        # bfloat16 transformer. One update can be below its output precision.
        residuals = []
        hook = owner.adapter.branches[0].register_forward_hook(
            lambda module, inputs, output: residuals.append(output.detach().clone())
        )
        try:
            with owner.scaled(1), torch.no_grad():
                field = runtime.predict(probe["latent"], probe["timestep"], probe["embedding"])
                assert torch.isfinite(field).all()
        finally:
            hook.remove()
    finally:
        owner.close()
    return cursor, _read_full(Checkpoint(**cursor["full"])), load_file(raw.path), torch.stack(residuals)


def _tiny_worker(directory, scratch):
    # A fresh process with independent RNG, game, transformer and optimizer.
    runtime = runtime_fixture()
    deadline = time.monotonic() + 45
    while not (directory / "ready.json").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Master did not publish a private endpoint")
        time.sleep(.05)
    run_worker(directory, "aux-1", scratch, runtime)


def test_joint2_live_merge_and_resume(tmp_path):
    runtime = runtime_fixture()
    cache = cache_fixture(tmp_path / "cache", runtime)
    frozen = deepcopy(runtime.transformer.state_dict())
    _, native, ordinary, native_field = _fit(tmp_path / "native", runtime, cache, 1, None)
    alone = _control(tmp_path / "solo-control")
    atomic_json(alone.directory / "revoked.json", ["retired"])
    initial, solo, control, solo_field = _fit(tmp_path / "solo", runtime, cache, 1, alone)
    assert initial["federated"]["checkpoint"]["revoked"] == ["retired"]
    assert equal_state(native["game"], solo["game"])
    assert equal_state(ordinary, control)
    assert torch.equal(solo_field, native_field)

    study = tmp_path / "study"
    session = _control(tmp_path / "live", workers=1)
    worker = multiprocessing.get_context("spawn").Process(
        target=_tiny_worker, args=(session.directory, tmp_path / "private-worker"),
    )
    worker.start()
    try:
        cursor, merged, weights, field = _fit(study, runtime, cache, 1, session)
        worker.join(20)
        assert worker.exitcode == 0
    finally:
        if worker.is_alive():
            worker.kill()
        worker.join()
    assert not (session.directory / "ready.json").exists()
    status = json.loads((session.directory / "status.json").read_text())
    assert status["phase"] == "complete" and status["accepted_syncs"] == 1
    assert status["active_workers"] == 0
    assert status["master_step"] == 1 and status["effective_steps"] == 2
    fed = cursor["federated"]
    event, = fed["events"]
    assert event["allocation_id"] == "aux-1" and event["merge_status"] == "merged"
    assert event["delta_norm"] > 0 and event["credited_steps"] == 1
    assert event["elapsed_ms"] >= 0 and fed["elapsed_ms"] >= 0
    assert event["end_ms"] - event["start_ms"] == event["elapsed_ms"]
    assert fed["end_ms"] - fed["start_ms"] == fed["elapsed_ms"]
    assert "token" not in json.dumps(fed) and "master_uri" not in json.dumps(fed)
    assert merged["game"]["completed_steps"] == 1
    assert equal_state(frozen, runtime.transformer.state_dict())
    assert weights.keys() == control.keys()
    assert any(not torch.equal(weights[k], control[k]) for k in control)
    assert torch.isfinite(field).all() and not torch.equal(field, solo_field)

    raw = Checkpoint(**cursor["raw"])
    kwargs = dict(sha256=raw.sha256, size_bytes=raw.bytes, model_identity=runtime.identity)
    delivery = verify_native_raw(Path(raw.path), **kwargs)
    assert delivery["completed_steps"] == 1
    assert delivery["raw"]["sha256"] == raw.sha256
    with pytest.raises(ValueError, match="whole-file pin"):
        verify_native_raw(raw.path, **dict(kwargs, sha256="0" * 64))
    with pytest.raises(ValueError, match="for this model"):
        verify_native_raw(raw.path, **dict(kwargs, model_identity="other"))

    # Restore with no workers and retain the previous contribution exactly once.
    restored, full, _, _ = _fit(study, runtime, cache, 2, _control(tmp_path / "resumed"))
    assert full["game"]["completed_steps"] == 2
    assert restored["federated"]["status"]["effective_steps"] == 3
    assert restored["federated"]["events"] == []
    assert equal_state(frozen, runtime.transformer.state_dict())


def test_federated_full_and_sync_receipt_recover_together(tmp_path, monkeypatch):
    runtime = runtime_fixture()
    cache = cache_fixture(tmp_path / "cache", runtime)
    study = tmp_path / "study"
    arm = training.arm_path(study, RATES)

    def fail_before_receipt(path, data):
        if path == arm / "updates" / "000001.json":
            raise RuntimeError("interrupted after FULL")
        atomic_json(path, data)

    with monkeypatch.context() as scoped:
        scoped.setattr(training, "atomic_json", fail_before_receipt)
        with pytest.raises(RuntimeError, match="interrupted after FULL"):
            _fit(study, runtime, cache, 1, _control(tmp_path / "before"))
    pending = json.loads((arm / "pending-update.json").read_text())
    assert Path(pending["output"]).exists()
    status = json.loads((tmp_path / "before/status.json").read_text())
    assert status["phase"] == "failed" and status["master_step"] == 0
    cursor, _, _, _ = _fit(study, runtime, cache, 1, _control(tmp_path / "after"))
    assert cursor["federated"] == pending["federated"]
    assert not (arm / "pending-update.json").exists()
    with pytest.raises(ValueError, match="Cannot switch federation"):
        _fit(study, runtime, cache, 2, None)
    cursor["federated"]["checkpoint"]["tensor_sha256"] = "0" * 64
    atomic_json(arm / "cursor.json", cursor)
    with pytest.raises(ValueError, match="checkpoint"):
        _fit(study, runtime, cache, 2, _control(tmp_path / "corrupt"))


def test_opt_in_and_private_epoch(tmp_path, monkeypatch):
    monkeypatch.delenv("ANIMA_FEDERATION_DIR", raising=False)
    assert Federation.from_environment() is None
    directory = tmp_path / "not-private"
    directory.mkdir()
    directory.chmod(0o755)
    monkeypatch.setenv("ANIMA_FEDERATION_DIR", str(directory))
    monkeypatch.setenv("ANIMA_FEDERATION_WORKERS", "-1")
    with pytest.raises(ValueError, match="worker count"):
        Federation.from_environment()
    monkeypatch.setenv("ANIMA_FEDERATION_WORKERS", "1")
    runtime = runtime_fixture()
    cache = cache_fixture(tmp_path / "cache", runtime)
    with pytest.raises(ValueError, match="private"):
        _fit(tmp_path / "study", runtime, cache, 1, Federation.from_environment())
    assert not runtime.mixer.adapters
    assert not (directory / "ready.json").exists()


def test_worker_rejects_wrong_target_index_before_opening_training(tmp_path):
    runtime = runtime_fixture()
    cache = cache_fixture(tmp_path / "cache", runtime)
    control = _control(tmp_path / "control")
    binding = dict(model=runtime.identity, cache="wrong index")
    atomic_json(control.directory / "ready.json",
                dict(schema=SCHEMA, binding=binding, contract=digest(binding), targets=str(cache.directory)))
    with pytest.raises(ValueError, match="target index differs"):
        run_worker(control.directory, "aux", tmp_path / "scratch", runtime)
    assert not (tmp_path / "scratch").exists()

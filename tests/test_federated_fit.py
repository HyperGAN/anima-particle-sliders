"""Small CPU Cosmos fixture. No pretrained weights, provider calls or GPUs."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
import multiprocessing
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import load_file
import torch

from hypergan.federated import AcceptedSyncGoal
from lumen_studio.contracts import atomic_json, digest
from lumen_studio.federated import SCHEMA, Federation, run_worker, validate_goal, verify_native_raw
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
    assert delivery["options"] == merged["options"]
    assert delivery["sources"] == merged["sources"]
    assert delivery["options"]["preset"] == "unified_v22"
    assert delivery["sources"]["joint_core"]["particlegan"] == "0.20.1"
    assert merged["game"]["config"]["boundary_mode"] == "strict"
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


def test_quality_first_is_an_explicit_federation_goal(tmp_path, monkeypatch):
    monkeypatch.setenv("ANIMA_FEDERATION_GOAL", "quality-first-v1")
    monkeypatch.delenv("ANIMA_FEDERATION_DIR", raising=False)
    with pytest.raises(ValueError, match="control directory"):
        Federation.from_environment()
    monkeypatch.setenv("ANIMA_FEDERATION_DIR", str(tmp_path))
    monkeypatch.delenv("ANIMA_FEDERATION_WORKERS", raising=False)
    session = Federation.from_environment()
    assert session.max_workers == 7
    assert session.goal == AcceptedSyncGoal(min_master_steps=112, min_accepted_syncs=512, max_master_steps=144)
    assert session.goal.stop_reason(dict(master_step=111, accepted_syncs=512)) is None
    assert session.goal.stop_reason(dict(master_step=112, accepted_syncs=511)) is None
    assert session.goal.stop_reason(dict(master_step=112, accepted_syncs=512)) == "target_met"
    assert session.goal.stop_reason(dict(master_step=144, accepted_syncs=511)) == "max_master_steps"
    monkeypatch.setenv("ANIMA_FEDERATION_WORKERS", "0")
    assert Federation.from_environment().max_workers == 0
    monkeypatch.setenv("ANIMA_FEDERATION_GOAL", "unknown")
    with pytest.raises(ValueError, match="known federation goal"):
        Federation.from_environment()


def _bounded(out, cache, federation, *, budget=8, preview=lambda *_: []):
    return training.train(out, cache, {}, RATES, budget, "fit", schedule_horizon=8,
                          preview=preview, federation=federation)


def test_live_goal_stops_off_grid_and_retains_terminal_raw(tmp_path, monkeypatch):
    out = SimpleNamespace(root=tmp_path / "study", runtime=runtime_fixture())
    cache = cache_fixture(tmp_path / "cache", out.runtime)
    goal = AcceptedSyncGoal(min_master_steps=1, min_accepted_syncs=1, max_master_steps=8)
    session = replace(_control(tmp_path / "live", workers=1), goal=goal)

    def preview(*_):
        assert not (session.directory / "ready.json").exists()
        return []

    worker = multiprocessing.get_context("spawn").Process(
        target=_tiny_worker, args=(session.directory, tmp_path / "private-worker"),
    )
    worker.start()
    try:
        result = _bounded(out, cache, session, preview=preview)
        worker.join(20)
        assert worker.exitcode == 0
    finally:
        if worker.is_alive():
            worker.kill()
        worker.join()
    arm = training.arm_path(out.root, RATES)
    committed = training.read(arm / "cursor.json")
    assert committed == training.read(arm / "updates/000001.json")
    assert not (arm / "updates/000002.json").exists()
    assert committed["raw"] == result["raw"] and result["step"] == 1
    assert training.read(arm / "previews/1.json")["raw"] == result["raw"]
    assert committed["federated"] == result["federated"]
    assert validate_goal(goal, result["federated"], step=1, budget=8) == "target_met"
    status = training.read(session.directory / "status.json")
    assert status["goal"] == asdict(goal) and status["stop_reason"] == "target_met"
    assert status["phase"] == "complete" and status["accepted_syncs"] == 1
    assert status["target_steps"] == 8 and status["master_step"] == 1

    # A retry with no remaining workers must reuse the exact terminal RAW.
    monkeypatch.setattr(training, "open_training", lambda *a, **kw: pytest.fail("unexpected restart"))
    retry = replace(_control(tmp_path / "cached"), goal=goal)
    assert _bounded(out, cache, retry) == result
    assert training.read(retry.directory / "status.json") == status
    with pytest.raises(ValueError, match="budget"):
        _bounded(out, cache, retry, budget=7)
    with pytest.raises(ValueError, match="federation goal"):
        _bounded(out, cache, replace(retry, goal=replace(goal, min_accepted_syncs=2)))
    with pytest.raises(ValueError, match="drop"):
        _bounded(out, cache, None)
    committed["federated"]["status"]["accepted_syncs"] = 0
    atomic_json(arm / "cursor.json", committed)
    with pytest.raises(ValueError, match="checkpoint"):
        _bounded(out, cache, retry)


@pytest.mark.parametrize("minimum,accepted,expected,reason", [
    (3, 0, 3, "target_met"),
    (1, 1, 8, "max_master_steps"),
])
def test_interrupted_goal_recovers_full_and_reason_without_extra_step(
    tmp_path, monkeypatch, minimum, accepted, expected, reason,
):
    out = SimpleNamespace(root=tmp_path / "study", runtime=runtime_fixture())
    cache = cache_fixture(tmp_path / "cache", out.runtime)
    goal = AcceptedSyncGoal(min_master_steps=minimum, min_accepted_syncs=accepted, max_master_steps=8)
    session = replace(_control(tmp_path / "first"), goal=goal)
    arm = training.arm_path(out.root, RATES)
    receipt = arm / "updates" / f"{expected:06d}.json"

    def interrupt(path, data):
        if path == receipt:
            raise RuntimeError("terminal FULL committed")
        atomic_json(path, data)

    with monkeypatch.context() as scoped:
        scoped.setattr(training, "atomic_json", interrupt)
        with pytest.raises(RuntimeError, match="terminal FULL committed"):
            _bounded(out, cache, session)
    pending = training.read(arm / "pending-update.json")
    assert pending["federated"]["stop_reason"] == reason
    assert training.read(arm / "cursor.json")["federated"]["stop_reason"] is None
    status = training.read(session.directory / "status.json")
    assert status["phase"] == "failed" and status["stop_reason"] is None
    assert status["master_step"] == expected - 1
    retry = replace(_control(tmp_path / "resumed"), goal=goal)
    result = _bounded(out, cache, retry)
    assert result["step"] == expected
    assert result["federated"] == pending["federated"]
    assert training.read(receipt) == training.read(arm / "cursor.json")
    assert training.read(receipt)["raw"] == result["raw"]
    assert not (arm / "pending-update.json").exists()
    assert not (arm / "updates" / f"{expected + 1:06d}.json").exists()
    assert training.read(retry.directory / "status.json")["stop_reason"] == reason

"""Exercise the phrase launcher without a model, credentials or GPU access."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from lumen_studio import phrase_cli


@pytest.fixture
def launch(monkeypatch, tmp_path):
    model, out = tmp_path / "model dir", tmp_path / "study"
    model.mkdir()
    captured = []
    monkeypatch.setattr(os, "environ", {})
    monkeypatch.setattr(os, "execve", lambda *args: captured.append(args))
    monkeypatch.setattr(phrase_cli, "find_spec", lambda name: True)
    args = ["--model-dir", str(model), "--out", str(out)]
    return args, captured


@pytest.mark.parametrize("flags,expected", [
    ([], None), (["--review-teachers"], "1"), (["--no-review-teachers"], "0"),
    (["--review-teachers", "--teachers-only"], "1"),
])
def test_phrase_launch_uses_primary_guard_and_one_literal_argument(launch, monkeypatch, flags, expected):
    args, captured = launch
    monkeypatch.setenv("ANIMA_POST_TRAINING_LEASE", "companion")
    monkeypatch.setenv("ANIMA_POST_TRAINING_SLOT", "2")
    monkeypatch.setenv("ANIMA_REGIME_TEACHERS_ONLY", "1")
    monkeypatch.setenv("SLIDERS_ANIMA_PYTHON", "other-interpreter")
    monkeypatch.setenv("ANIMA_WORKER_RAM_GIB", "18")
    monkeypatch.setenv("SLIDERS_WORKER_PROCESS_GROUP", "1")
    phrase = "sunlight --gpu 2 ; echo 'literal words'"
    phrase_cli.main([*args, "--gpu", "0", "--vibe", phrase, *flags])
    (exe, command, env), = captured
    assert exe == sys.executable == env["SLIDERS_ANIMA_PYTHON"]
    guard, worker = Path(command[2]), Path(command[4])
    assert command == [exe, "-u", str(guard), "0", str(worker), phrase]
    assert guard == worker.parents[1] / "post-training/guard.py"
    assert worker == guard.parents[1] / "vibe-regime/regime.py"
    assert env["ANIMA_POST_TRAINING_ROOT"] == args[3] and env["SLIDERS_ANIMA_MODEL"] == args[1]
    assert env["ANIMA_POST_TRAINING_PRODUCT"] == str(worker.parents[2])
    assert env["ANIMA_POST_TRAINING_LEASE"] == "training" and env["ANIMA_POST_TRAINING_SLOT"] == "1"
    assert env.get("ANIMA_REGIME_REVIEW_TEACHERS") == expected
    assert env.get("ANIMA_REGIME_TEACHERS_ONLY") == ("1" if "--teachers-only" in flags else None)
    assert env["ANIMA_WORKER_RAM_GIB"] == "18" and env["SLIDERS_WORKER_PROCESS_GROUP"] == "1"
    assert not Path(args[3]).exists()


@pytest.mark.parametrize("options", [
    ["--vibe", " ", "--gpu", "1"], ["--vibe=--other-option", "--gpu", "1"],
    ["--vibe", "light", "--gpu", "0,1"], ["--vibe", "light", "--gpu=--help"],
    ["--vibe", "light", "--gpu", "-1"], ["--vibe", "light", "--gpu", "1", "--review"],
    ["--vibe", "light", "--gpu", "0", "--worker", "other.py"],
])
def test_invalid_options_cannot_launch_a_worker(launch, options):
    args, captured = launch
    with pytest.raises(SystemExit) as error:
        phrase_cli.main(args + options)
    assert error.value.code == 2 and not captured


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the native guard uses Linux leases")
def test_guard_refuses_locked_training_slot_and_low_memory(tmp_path):
    import fcntl

    pytest.importorskip("psutil")
    model, locks, stubs, out = (tmp_path / name for name in ("model", "locks", "bin", "out"))
    for directory in (model, locks, stubs):
        directory.mkdir()
    command = [sys.executable, "-m", "lumen_studio.phrase_cli", "--model-dir", str(model), "--out", str(out),
               "--gpu", "0", "--vibe", "sunlight", "--teachers-only"]
    env = {"PATH": str(stubs), "HOME": str(tmp_path), "PYTHONPATH": str(phrase_cli.PRODUCT),
           "ANIMA_GPU_LOCK_DIR": str(locks), "ANIMA_POST_TRAINING_SLOT": "2",
           "ANIMA_POST_TRAINING_LEASE": "companion", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}

    def refused(message):
        result = subprocess.run(command, env=env, cwd=tmp_path, timeout=15, capture_output=True, text=True, check=False)
        assert result.returncode == 75 and message in result.stdout, result.stdout + result.stderr
        assert not list((out / "runs").iterdir())

    with (locks / "gpu-0-anima-adult-sliders-production.lock").open("a+") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        refused("lease busy")
    # The stub is the only executable on PATH. The guard sees one MiB free.
    probe = stubs / "nvidia-smi"
    probe.write_text("#!/bin/sh\necho 1\n")
    probe.chmod(0o700)
    refused("Entry refused")

"""Guard entry probes use private lock files and synthetic memory measurements."""
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

PRIMARY = ("adult-sliders-production", "duration-active", "post-training")


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research/post-training"))
    import guard

    monkeypatch.setattr(guard, "ROOT", tmp_path / "untouched")
    monkeypatch.setattr(guard, "LOCKS", tmp_path / "shared" / "leases")
    for key in ("ANIMA_WORKER_RAM_GIB", "ANIMA_HOST_RESERVE_GIB",
                "ANIMA_POST_TRAINING_LEASE", "ANIMA_POST_TRAINING_SLOT"):
        monkeypatch.delenv(key, raising=False)
    memory = SimpleNamespace(free=13 * 1024, available=18 * guard.GIB)

    def nv(gpu, field):
        assert gpu == 3 and field == "gpu=memory.free"
        return [str(memory.free)]

    monkeypatch.setattr(guard, "nv", nv)
    monkeypatch.setattr(guard.psutil, "virtual_memory", lambda: memory)
    return guard, memory


def test_primary_probe_is_read_only_at_the_exact_entry_floors(host, monkeypatch, capsys):
    guard, memory = host
    # Environment settings for a different role must never weaken this check.
    monkeypatch.setenv("ANIMA_POST_TRAINING_LEASE", "inference")
    monkeypatch.setenv("ANIMA_POST_TRAINING_SLOT", "2")
    assert guard.preflight(3) == dict(gpu=3, free_mib=13312, host_available_mib=18432, blockers=[])
    memory.free -= 1
    memory.available -= 1
    assert guard.preflight(3) == dict(gpu=3, free_mib=13311, host_available_mib=18431,
                                     blockers=["gpu_free_mib", "host_available_mib"])
    assert not guard.ROOT.exists() and not guard.LOCKS.parent.exists()
    assert capsys.readouterr() == ("", "")


def test_fractional_ram_budget_and_reserve(host, monkeypatch):
    guard, memory = host
    monkeypatch.setenv("ANIMA_WORKER_RAM_GIB", "10.25")
    monkeypatch.setenv("ANIMA_HOST_RESERVE_GIB", "1.5")
    memory.available = int(11.75 * guard.GIB)
    assert guard.preflight(3)["blockers"] == []
    memory.available -= 1
    assert guard.preflight(3)["blockers"] == ["host_available_mib"]
    monkeypatch.setenv("ANIMA_WORKER_RAM_GIB", "nan")
    with pytest.raises(ValueError, match="budget"):
        guard.preflight(3)


@pytest.mark.parametrize("gpu", [-1, "3", 3., True, "GPU-abc", "MIG-abc"])
def test_only_physical_indices_are_accepted(host, gpu):
    guard, _ = host
    with pytest.raises(ValueError, match="physical"):
        guard.preflight(gpu)


def test_lock_order_contention_and_cleanup(host, monkeypatch):
    guard, memory = host
    guard.LOCKS.mkdir(parents=True)
    paths = [guard.LOCKS / f"gpu-3-anima-{name}.lock" for name in PRIMARY]
    for path in paths:
        path.write_text("existing owner information")
    memory.free = 0
    order = []
    lock = fcntl.flock

    def ordered(lease, flags):
        assert flags == fcntl.LOCK_EX | fcntl.LOCK_NB
        order.append(Path(lease.name))
        lock(lease, flags)

    monkeypatch.setattr(guard.fcntl, "flock", ordered)
    with paths[-1].open("r+") as occupied:
        lock(occupied, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert guard.preflight(3)["blockers"] == ["lease_busy", "gpu_free_mib"]
        assert order == paths
        for path in paths[:-1]:
            with path.open("r+") as released:
                lock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert guard.preflight(3)["blockers"] == ["gpu_free_mib"]
    for path in paths:
        assert path.read_text() == "existing owner information"
        with path.open("r+") as released:
            lock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not guard.ROOT.exists()


def test_malformed_lock_path_is_reported_without_modifying_it(host):
    guard, _ = host
    guard.LOCKS.mkdir(parents=True)
    bad = guard.LOCKS / "gpu-3-anima-duration-active.lock"
    bad.mkdir()
    assert guard.preflight(3)["blockers"] == ["lock_access"]
    assert list(guard.LOCKS.iterdir()) == [bad]


def test_unavailable_lock_parent_is_a_blocker(host):
    guard, _ = host
    guard.LOCKS.parent.mkdir()
    guard.LOCKS.symlink_to("unavailable", target_is_directory=True)
    assert guard.preflight(3)["blockers"] == ["lock_access"]


def test_unrelated_leases_do_not_block_the_primary_slot(host):
    guard, _ = host
    guard.LOCKS.mkdir(parents=True)
    for name in ("post-training-second", "post-training-companion"):
        with (guard.LOCKS / f"gpu-3-anima-{name}.lock").open("a+") as other:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert guard.preflight(3)["blockers"] == []


@pytest.mark.parametrize("role,slot,floor,names", [
    ("training", "1", 13, PRIMARY),
    ("training", "2", 18, ("post-training-second",)),
    ("inference", "1", 11, ("post-training-companion",)),
])
def test_guard_keeps_role_floors_and_launch_receipts(host, monkeypatch, role, slot, floor, names):
    guard, memory = host
    monkeypatch.setenv("ANIMA_POST_TRAINING_LEASE", role)
    monkeypatch.setenv("ANIMA_POST_TRAINING_SLOT", slot)
    attempts = []

    def launch(command, **kwargs):
        attempts.append(command)
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "3"
        assert len(kwargs["pass_fds"]) == len(names)
        return SimpleNamespace(pid=123, poll=lambda: 0, wait=lambda: 0)

    monkeypatch.setattr(guard.subprocess, "Popen", launch)
    memory.free = floor * 1024 - 1
    args = ["arm/one", "extra"]
    assert guard.run(3, "worker.py", args) == 75
    logs = guard.ROOT / "runs"
    assert not attempts and not list(logs.iterdir())
    assert {p.name for p in guard.LOCKS.iterdir()} == {f"gpu-3-anima-{name}.lock" for name in names}
    memory.free += 1
    assert guard.run(3, "worker.py", args) == 0 and len(attempts) == 1
    log, = logs.glob("worker-arm-one+1-*.log")
    assert json.loads(log.with_suffix(".terminal.json").read_bytes()) == dict(
        gpu=3, returncode=0, reason=None, peak_gpu_mib=0)

"""Run one worker under this campaign's GPU lease, entry floors and owned caps."""

from contextlib import ExitStack
import ctypes
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import psutil

from campaign import CODE, ROOT

GIB = 2**30
# Keep sharing leases with older campaigns on an equipped host.
legacy_locks = Path("/mnt/nvme/sliders/locks")
LOCKS = Path(os.environ.get("ANIMA_GPU_LOCK_DIR") or (
    legacy_locks if legacy_locks.is_dir() else Path.home() / ".cache" / "sliders" / "locks"
))


def stop_family(child, managed):
    if managed:
        # The Studio job owns our process group. Kill only this worker's family on a guard failure.
        try:
            process = psutil.Process(child.pid)
            family = [*process.children(recursive=True), process]
        except psutil.NoSuchProcess:
            return
        for member in family:
            try:
                member.kill()
            except psutil.NoSuchProcess:
                pass
    else:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)


def nv(gpu, field):
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-" + field, "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    ).splitlines()


def _lease_paths(gpu, *, training, second):
    names = (
        ["post-training-second"]
        if second
        else ["adult-sliders-production", "duration-active", "post-training"]
        if training
        else ["post-training-companion"]
    )
    lease_gpu = str(gpu)
    if not lease_gpu.isdecimal():
        lease_gpu = nv(gpu, "gpu=index")[0].strip()
        if not lease_gpu.isdecimal():
            raise ValueError("Could not identify physical GPU for lease")
    return [LOCKS / f"gpu-{int(lease_gpu)}-anima-{name}.lock" for name in names]


def _lock(leases):
    for lease in leases:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _entry(gpu, *, training, second):
    free = int(nv(gpu, "gpu=memory.free")[0])
    host = psutil.virtual_memory().available
    host_budget = float(os.environ.get("ANIMA_WORKER_RAM_GIB", 24))
    host_reserve = float(os.environ.get("ANIMA_HOST_RESERVE_GIB", 2))
    if not (0 < host_budget < float("inf") and 0 <= host_reserve < float("inf")):
        raise ValueError("Invalid Anima worker RAM budget or host reserve")
    # Model load peaks around 15.4 GiB. The RSS cap covers later training work.
    blockers = []
    if free < (18 if second else 13 if training else 11) * 1024:
        blockers.append("gpu_free_mib")
    if host < (min(16, host_budget) + host_reserve) * GIB:
        blockers.append("host_available_mib")
    return free, host, host_budget, host_reserve, blockers


def preflight(gpu: int) -> dict:
    """Probe the primary training slot without reserving it or creating any files."""
    if type(gpu) is not int or gpu < 0:
        raise ValueError("Expected a nonnegative physical GPU index")
    blockers = []
    try:
        with ExitStack() as stack:
            leases = []
            for path in _lease_paths(gpu, training=True, second=False):
                try:
                    leases.append(stack.enter_context(path.open("r+")))
                except FileNotFoundError:
                    # An absent lease is free. Check whether run() would be
                    # able to create it, leaving the shared namespace untouched.
                    parent = next(p for p in path.parents if p.exists() or p.is_symlink())
                    if path.is_symlink() or not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
                        raise PermissionError(path)
            _lock(leases)
    except BlockingIOError:
        blockers.append("lease_busy")
    except OSError:
        blockers.append("lock_access")
    # Release the probes before waiting for nvidia-smi. Launch always rechecks.
    free, host, _, _, memory = _entry(gpu, training=True, second=False)
    return dict(gpu=gpu, free_mib=free, host_available_mib=host // 2**20, blockers=blockers + memory)


def run(gpu, worker, arguments, product=None):
    if not re.fullmatch(r"(?:[0-9]+|(?:GPU|MIG)-[a-zA-Z0-9-]+)", str(gpu)):
        raise ValueError("Expected one GPU index or UUID")
    parent = os.getpid()

    def death_guard():
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL) != 0 or os.getppid() != parent:
            os._exit(1)

    logs = ROOT / "runs"
    logs.mkdir(parents=True, exist_ok=True)
    label = re.sub(r"[^\w-]+", "-", arguments[0] if arguments else "all")[:80] + (f"+{len(arguments) - 1}" if len(arguments) > 1 else "")
    stem = logs / f"{Path(worker).stem}-{label}-{time.time_ns()}"
    # Training shares the equipped study's per-card leases. Inference-only calibration takes this
    # campaign's own lease and a higher host entry floor, so the study's companions keep room.
    # Building a run's targets is short and takes the training slot it is about to use.
    training = (Path(worker).name in ("fit.py", "quiet_targets.py")
                or os.environ.get("ANIMA_POST_TRAINING_LEASE") == "training")
    # A second training of this campaign may share a card that has the room. It takes its own
    # lease and needs the first one's peak left free on entry, above the usual floor.
    second = training and os.environ.get("ANIMA_POST_TRAINING_SLOT") == "2"
    LOCKS.mkdir(parents=True, exist_ok=True)
    leases = [path.open("a+") for path in _lease_paths(gpu, training=training, second=second)]
    try:
        _lock(leases)
    except BlockingIOError:
        print(f"GPU {gpu} lease busy", flush=True)
        return 75
    free, host, host_budget, host_reserve, blockers = _entry(gpu, training=training, second=second)
    if blockers:
        print(f"Entry refused: GPU {free} MiB free, host {host / GIB:.1f} GiB", flush=True)
        return 75
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTHONPATH=str(product or ROOT / "product"),
        ANIMA_POST_TRAINING_ROOT=str(ROOT),
        ANIMA_RETEST_STUDY=str(ROOT),
        OMP_NUM_THREADS="2",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONOPTIMIZE="0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    if env.get("ANIMA_COMPARISON_ARCHITECTURE") and env.get("SLIDERS_ANIMA_COMPARISON_LIBS"):
        env["PYTHONPATH"] += os.pathsep + env["SLIDERS_ANIMA_COMPARISON_LIBS"]
    elif env.get("ANIMA_TRAINING_FORMULATION") == "anima-2b-v2" and env.get("SLIDERS_ANIMA_V2_LIBS"):
        env["PYTHONPATH"] += os.pathsep + env["SLIDERS_ANIMA_V2_LIBS"]
    elif env.get("ANIMA_TRAINING_FORMULATION") == "particle-joint-1600-v1" and env.get("SLIDERS_ANIMA_JOINT_LIBS"):
        env["PYTHONPATH"] += os.pathsep + env["SLIDERS_ANIMA_JOINT_LIBS"]
    elif env.get("ANIMA_TRAINING_FORMULATION") == "particle-joint2-r16-v1" and env.get("SLIDERS_ANIMA_JOINT2_LIBS"):
        env["PYTHONPATH"] += os.pathsep + env["SLIDERS_ANIMA_JOINT2_LIBS"]
    with stem.with_suffix(".log").open("x", buffering=1) as log:
        managed = os.environ.get("SLIDERS_WORKER_PROCESS_GROUP") == "1"
        child = subprocess.Popen(
            [os.environ.get("SLIDERS_ANIMA_PYTHON") or sys.executable, "-u", str(CODE / worker), *arguments],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=not managed,
            preexec_fn=death_guard,
            pass_fds=tuple(lease.fileno() for lease in leases),
        )
        print(f"{worker} {arguments} on GPU {gpu}, PID {child.pid}, log {log.name}", flush=True)
        reason, peak, pids = None, 0, {child.pid}
        try:
            while child.poll() is None:
                try:
                    process = psutil.Process(child.pid)
                    family = [process, *process.children(recursive=True)]
                    pids.update(p.pid for p in family)
                    rss = sum(p.memory_info().rss for p in family)
                except psutil.NoSuchProcess:
                    continue
                rows = [line.split(",") for line in nv(gpu, "compute-apps=pid,used_gpu_memory")]
                used = sum(int(mib) for pid, mib in rows if int(pid) in pids)
                peak = max(peak, used)
                free = int(nv(gpu, "gpu=memory.free")[0])
                host = psutil.virtual_memory().available
                if free < 5 * 1024 or host < host_reserve * GIB:
                    reason = f"live floor crossed: GPU {free} MiB, host {host / GIB:.1f} GiB"
                elif used > 20 * 1024 or rss > host_budget * GIB:
                    reason = f"owned cap crossed: GPU {used} MiB, RSS {rss / GIB:.1f} GiB"
                if reason:
                    break
                time.sleep(2)
        finally:
            if child.poll() is None:
                stop_family(child, managed)
            code = child.wait()
            terminal = dict(gpu=gpu, returncode=code, reason=reason, peak_gpu_mib=peak)
            stem.with_suffix(".terminal.json").write_text(json.dumps(terminal, indent=2) + "\n")
            print(terminal, flush=True)
    return (128 - code if code < 0 else code) or (1 if reason else 0)


if __name__ == "__main__":
    product = os.environ.get("ANIMA_POST_TRAINING_PRODUCT")
    sys.exit(run(sys.argv[1], sys.argv[2], sys.argv[3:], product))

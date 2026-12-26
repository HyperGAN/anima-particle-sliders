"""Trusted, single-host HyperGAN fit for the ordinary Anima Turbo Joint2 study.

Only the master owns a study, its committed steps and the published slider.
Workers read the verified field cache and run independent, disposable games.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import time
from typing import TYPE_CHECKING

from .contracts import atomic_json, digest, file_hash

if TYPE_CHECKING:
    from hypergan.federated import AcceptedSyncGoal

SCHEMA = "anima-federated-fit-v1"
QUALITY_FIRST_GOAL = "quality-first-v1"


def validate_goal(goal: AcceptedSyncGoal, federated: dict, *, step: int, budget: int):
    """Check even a cached observation against its committed HyperGAN counters."""
    if (not isinstance(federated, dict) or federated.get("goal") != asdict(goal)
            or type(budget) is not int or budget != goal.max_master_steps
            or type(step) is not int or not 0 <= step <= budget):
        raise ValueError("The saved federation goal or budget differs")
    status = federated["status"]
    checkpoint = federated["checkpoint"]
    # A cached RAW can be returned without reopening EmbeddedMaster. Verify
    # its state receipt in that path as well as on a live FULL restore.
    payload = {k: v for k, v in checkpoint.items() if k != "checksum"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if (checkpoint.get("checksum") != hashlib.sha256(encoded).hexdigest()
            or checkpoint["contract"] != hashlib.sha256(federated["contract"].encode()).hexdigest()
            or status["target_steps"] != budget or status["master_step"] != step
            or any(type(status[k]) is not int or status[k] != checkpoint[k]
                   for k in ("master_step", "accepted_syncs", "worker_steps", "rejected_syncs"))
            or status["effective_steps"] != step + status["worker_steps"]):
        raise ValueError("The saved federation goal differs from its checkpoint")
    reason = goal.stop_reason(status)
    if federated.get("stop_reason", "") != reason:
        raise ValueError("The saved federation stop reason differs")
    return reason


def _goal_fields(goal, status):
    if goal is None:
        return {}
    return dict(goal=asdict(goal), stop_reason=goal.stop_reason(status))


def verify_native_raw(path: str | Path, *, sha256: str, size_bytes: int, model_identity):
    """Check a released native RAW and its two sidecars against the master's pin.

    Returns the native lineage and sidecar digests for a delivery receipt. The
    caller still checks the requested recipe, step, strength and qualification.
    """
    from lumen_studio_scoped.training import Checkpoint, _read_parent

    if type(size_bytes) is not int or size_bytes <= 0:
        raise ValueError("Expected a positive native RAW byte count")
    pin = Checkpoint(path=str(Path(path).absolute()), bytes=size_bytes, sha256=sha256)
    return _read_parent(pin, model_identity)


def _private_directory(directory: Path):
    if not directory.is_absolute() or directory.is_symlink() or not directory.is_dir():
        raise ValueError("An absolute private federation directory is required")
    info = directory.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("The federation directory must be private to this user")


def _binding(owner, cache, *, master_seed: int, master_cohort: str, goal=None):
    # Independent worker seeds are the only intentional difference in the
    # fit options. Include the complete index so a reordered shard also fails.
    return dict(schema=SCHEMA, model=owner.runtime.identity, cache=digest(cache.index),
                sources=owner.sources, integration=file_hash(__file__),
                options=dict(owner.options, seed=master_seed), cohort=master_cohort,
                **(dict(goal=goal) if goal is not None else {}))


@dataclass(frozen=True)
class Federation:
    directory: Path
    max_workers: int = 8
    wait_seconds: float = 0
    goal: AcceptedSyncGoal | None = None

    def __post_init__(self):
        if (type(self.max_workers) is not int or not 0 <= self.max_workers <= 64
                or not math.isfinite(self.wait_seconds) or not 0 <= self.wait_seconds <= 120):
            raise ValueError("Invalid federation worker count or initial wait")
        if self.goal is not None:
            from hypergan.federated import AcceptedSyncGoal

            if not isinstance(self.goal, AcceptedSyncGoal) or self.goal.min_master_steps < 1:
                raise ValueError("A federation goal requires a positive master minimum")

    @classmethod
    def from_environment(cls):
        directory = os.environ.get("ANIMA_FEDERATION_DIR")
        goal = None
        if (name := os.environ.get("ANIMA_FEDERATION_GOAL")) is not None:
            if not directory or name != QUALITY_FIRST_GOAL:
                raise ValueError("Expected a known federation goal and a control directory")
            from hypergan.federated import AcceptedSyncGoal

            goal = AcceptedSyncGoal(min_master_steps=112, min_accepted_syncs=512, max_master_steps=144)
        if directory is None:
            return None
        return cls(Path(directory), int(os.environ.get("ANIMA_FEDERATION_WORKERS", "7" if goal else "8")),
                   float(os.environ.get("ANIMA_FEDERATION_WAIT_SECONDS", "0")), goal=goal)

    def publish_completed(self, record):
        """A retry can finish from a committed RAW without opening a master."""
        _private_directory(self.directory)
        path = self.directory / "status.json"
        status = record["status"]
        complete = dict(status, phase="complete", active_workers=0, queue_depth=0,
                        **_goal_fields(self.goal, status))
        if (self.directory / "ready.json").exists() or (path.exists() and json.loads(path.read_text()) != complete):
            raise FileExistsError("Cannot overwrite an existing federation session")
        atomic_json(path, complete)

    @contextmanager
    def master(self, owner, cache, target_steps, previous):
        from hypergan.federated import EmbeddedMaster

        _private_directory(self.directory)
        ready = self.directory / "ready.json"
        if ready.exists() or (self.directory / "status.json").exists():
            raise FileExistsError("A fresh control directory is required on every master launch")
        binding = _binding(owner, cache, master_seed=owner.options["seed"], master_cohort=owner.cohort_id,
                           goal=asdict(self.goal) if self.goal else None)
        contract = digest(binding)
        if previous is not None and previous["contract"] != contract:
            raise ValueError("The saved federation belongs to a different Anima fit")
        token = secrets.token_urlsafe(32)
        with EmbeddedMaster(owner.game.federated_parameters(), contract=contract, token=token,
                            bind="127.0.0.1:0", max_workers=self.max_workers, step=owner.step,
                            checkpoint=previous["checkpoint"] if previous is not None else None) as master:
            session = _MasterFit(master, contract, target_steps, self.directory, goal=self.goal)
            phase = "failed"
            try:
                session.publish()
                session.revoke_retired()
                if self.max_workers and owner.step < target_steps and not session.stopped():
                    atomic_json(ready, dict(schema=SCHEMA, master_uri=master.uri, token=token,
                                           contract=contract, binding=binding,
                                           target_steps=target_steps,
                                           targets=str(cache.directory.resolve())))
                    # Opt-in grace for very short fits. A missed round never
                    # prevents a master from making progress alone.
                    deadline = time.monotonic() + self.wait_seconds
                    while time.monotonic() < deadline and not master.status()["queue_depth"]:
                        time.sleep(.05)
                yield session
                phase = "complete"
            finally:
                ready.unlink(missing_ok=True)
                session.publish(phase)


@dataclass
class _MasterFit:
    master: object
    contract: str
    target_steps: int
    directory: Path
    goal: AcceptedSyncGoal | None = None
    revoked: set[str] = field(default_factory=set)
    committed: dict = field(default_factory=dict)

    def revoke_retired(self):
        path = self.directory / "revoked.json"
        if not path.exists():
            return
        retired = json.loads(path.read_text())
        if not isinstance(retired, list) or not all(isinstance(key, str) for key in retired):
            raise ValueError("Expected an array of retired allocation IDs")
        for key in set(retired) - self.revoked:
            self.master.revoke(key)
            self.revoked.add(key)

    def status(self):
        return dict(self.master.status(), target_steps=self.target_steps)

    def stopped(self):
        return self.goal is not None and self.goal.stop_reason(self.status()) is not None

    def publish(self, phase="fit"):
        if phase == "fit":
            self.committed = self.status()
        else:
            # A failed save may leave live counters ahead of the cursor.
            self.committed.update(active_workers=0, queue_depth=0)
        atomic_json(self.directory / "status.json",
                    dict(self.committed, phase=phase, **_goal_fields(self.goal, self.committed)))

    def checkpoint(self, events, start_ms=0, end_ms=0):
        status = self.status()
        return dict(contract=self.contract, checkpoint=self.master.state_dict(),
                    events=events, start_ms=start_ms, end_ms=end_ms,
                    elapsed_ms=end_ms - start_ms, status=status, **_goal_fields(self.goal, status))

    def advance(self, step, start_ms, end_ms):
        self.revoke_retired()
        events = self.master.advance(step=step)
        if step == self.target_steps or self.stopped():
            # Release already queued rounds; do not start another local step
            # while the final native FULL, RAW and previews are being written.
            (self.directory / "ready.json").unlink(missing_ok=True)
        return self.checkpoint(events, start_ms, end_ms)


def run_worker(directory: Path, worker_id: str, scratch: Path, runtime):
    """Join one live fit. Never run teacher selection, verification or publication."""
    from hypergan.federated import EmbeddedWorker
    from hypergan.federated.transport import TransportError
    from lumen_studio_scoped import open_training
    from .cache import TargetCache
    from .joint_critic import JOINT2, JOINT_SIGMA
    from .model_profiles import sampling
    from .study.training import check_native_cache

    _private_directory(directory)
    ready = directory / "ready.json"
    try:
        launch = json.loads(ready.read_text())
    except FileNotFoundError:
        return  # The master completed during startup.
    binding = launch["binding"]
    if (launch["schema"] != SCHEMA or digest(binding) != launch["contract"]
            or sampling(runtime).mode != "turbo" or runtime.identity != binding["model"]):
        raise ValueError("Wrong model or federation contract")
    # CachedResponses in open_training validates paths, shard hashes, model
    # identity and row ordering before a worker can fetch any master tensors.
    cache = TargetCache(launch["targets"], verify=False)
    if digest(cache.index) != binding["cache"]:
        raise ValueError("Federated target index differs")
    options = binding["options"]
    seed = int(digest([options["seed"], worker_id])[:15], 16)
    owner = open_training(
        runtime, cache, scratch, options["variation"], mode="fresh",
        cohort_id="anima-worker-" + digest([binding["cohort"], worker_id]),
        architecture=JOINT2, sigma=JOINT_SIGMA, preset="unified_v22",
        seed=seed, batch_size=2, total_steps=options["total_steps"], ema_decay=None,
        native_admission=lambda request: check_native_cache(runtime, cache, request),
        **options["learning_rates"],
    )
    try:
        local = _binding(owner, cache, master_seed=options["seed"], master_cohort=binding["cohort"],
                         goal=binding.get("goal"))
        if digest(local) != launch["contract"]:
            raise ValueError("Worker runtime or fit options differ from the master")
        with EmbeddedWorker(owner.game.federated_parameters(), contract=launch["contract"],
                            master_uri=launch["master_uri"], token=launch["token"],
                            allocation_id=worker_id) as worker:
            while ready.is_file() and owner.step < options["total_steps"]:
                owner.update()
                if not ready.is_file():
                    break
                event = worker.sync(local_steps=1)
                if event["phase"] == "stopped" or event["master_step"] >= launch["target_steps"]:
                    break
    except (TransportError, OSError):
        # A master may retire the lease while the worker is loading, stepping
        # or waiting for acknowledgement of a round.
        if ready.is_file():
            raise
    finally:
        owner.close()


def main():
    import torch
    from .model_profiles import load_runtime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    args = parser.parse_args()
    _private_directory(args.directory)
    if not (args.directory / "ready.json").is_file():
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    runtime = load_runtime(args.model, "cuda:0", mode="turbo", verify=True, checkpointing=True)
    try:
        if (args.directory / "ready.json").is_file():
            run_worker(args.directory, args.worker_id, args.scratch, runtime)
    finally:
        runtime.close()


if __name__ == "__main__":
    main()

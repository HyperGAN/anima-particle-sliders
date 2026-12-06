"""Cycle28 spectral ablation in the recovered, hash-locked original paired toy."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import threading

import torch
from torch import nn

import paired_form_113fb9e as benchmark

SOURCE = "2970f7c52bbef6239942adb329567decf79279b9e3aa7bf22a2a3bf8904e0a6e"
METHOD = "pairform-archg-s015"
ARM_SN, ARM_FREE = "spectral", "first-effective-ordinary"
CHECKPOINTS = (100, 250, 500, 1000, 2000, 3000)
SEEDS = (20261204, 20261205, 20261206)


def tensor_hash(tensor):
    return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def matched(critic, ordinary, device):
    matrices = [i for i, layer in enumerate(critic.enc) if isinstance(layer, nn.Linear)]
    if matrices != [0, 2, 4]:
        raise ValueError("Unexpected original architecture")
    critic = critic.to(device)
    reference, probe = deepcopy(critic), []
    # Deterministic nonzero inputs exercise all three linear layers without consuming RNG.
    width = reference.enc[0].in_features
    x = torch.linspace(-1, 1, 4 * width, device=device).reshape(4, width)
    with torch.no_grad():
        expected = reference.enc(x)
        for i in matrices:
            target = reference.enc[i].weight
            probe.append(tensor_hash(target))
            if ordinary:
                nn.utils.remove_spectral_norm(critic.enc[i]).weight.copy_(target)
        actual = deepcopy(critic).enc(x)
        if not torch.equal(actual, expected):
            raise ValueError("First effective encoder outputs differ")
    return critic, dict(matrices=probe, first_encoder=tensor_hash(expected))


def cpu_check():
    original = benchmark.PairedFormCritic
    for seed in SEEDS:
        infos = []
        for ordinary in (False, True):
            torch.manual_seed(seed)
            base = original(response_scale=1, width=128, depth=2, sn=True)
            before = torch.get_rng_state().clone()
            critic, info = matched(base, ordinary, "cpu")
            if not torch.equal(before, torch.get_rng_state()):
                raise ValueError("Matrix matching consumed RNG")
            hooks = sum(hasattr(layer, "weight_orig") for layer in critic.enc)
            if hooks != (0 if ordinary else 3):
                raise ValueError("Wrong number of spectral parametrizations")
            infos.append(info)
        if infos[0] != infos[1]:
            raise ValueError("Init differs across arms")
    print("All CPU first-forward/RNG checks passed", flush=True)


def train(seed, arm, output, pilot):
    if sha256(Path(benchmark.__file__).read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Original benchmark hash mismatch")
    if (pilot and (seed != 20261203 or arm != ARM_FREE)) or (not pilot and seed not in SEEDS):
        raise ValueError("Fit outside registration")
    initial = {}
    device = torch.device("cuda:0")
    original = benchmark.PairedFormCritic

    def factory(**options):
        if options != dict(response_scale=1.0, width=128, depth=2, sn=True):
            raise ValueError("Original method architecture changed")
        reference = original(**options)
        before_cpu = torch.get_rng_state().clone()
        before_cuda = torch.cuda.get_rng_state(device).clone()
        critic, values = matched(reference, arm == ARM_FREE, device)
        if not torch.equal(before_cpu, torch.get_rng_state()) or not torch.equal(before_cuda, torch.cuda.get_rng_state(device)):
            raise ValueError("Ablation consumed extra RNG")
        initial.update(values, cpu_rng=tensor_hash(before_cpu), cuda_rng=tensor_hash(before_cuda))
        return critic

    stop = threading.Event()
    watch = {"driver_peak_mib": 0}
    def observe():
        import os
        while not stop.is_set():
            query = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
            for row in query.stdout.splitlines():
                pid, used = row.split(", ")
                if int(pid) == os.getpid():
                    watch["driver_peak_mib"] = max(watch["driver_peak_mib"], int(used))
            stop.wait(.35)
    output.parent.mkdir(parents=True, exist_ok=True)
    observer = threading.Thread(target=observe, daemon=True)
    observer.start()
    benchmark.PairedFormCritic = factory
    try:
        result = benchmark.train_pgan(METHOD, steps=8 if pilot else 3000, seed=seed, batch_size=32,
                                      eval_at=(8,) if pilot else CHECKPOINTS, device=device)
    except Exception as exc:
        output.with_suffix(".failed.json").write_text(json.dumps(dict(arm=arm, seed=seed, reason=repr(exc)))+"\n")
        raise
    finally:
        stop.set()
        observer.join()
        benchmark.PairedFormCritic = original
    if watch["driver_peak_mib"] <= 0:
        raise RuntimeError("Missing driver allocation observation")
    result.update(arm=arm, initial=initial, pilot=pilot, source_sha256=SOURCE,
                  gpu_memory=dict(watch, torch_reserved_bytes=torch.cuda.max_memory_reserved(device)))
    tmp = output.with_suffix(".partial")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm", choices=(ARM_SN, ARM_FREE))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu-budget-mib", type=int, default=2048)
    args = parser.parse_args()
    if args.cpu_check:
        cpu_check()
    else:
        train(args.seed, args.arm, args.output, args.pilot)

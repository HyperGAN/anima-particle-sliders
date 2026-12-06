"""Add an external native GPU reservation to the registered toy launcher's admissions."""
import json
from pathlib import Path
import subprocess
import sys
import time

def read(path):
    return json.loads(path.read_text())


def command_line(pid):
    try:
        return Path('/proc', str(pid), 'cmdline').read_bytes().split(b'\x00')
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return []


def guard(config, gpu, free):
    extra = config.with_name(f'gpu{gpu}-additional-reservation.json')
    reservations = [read(p) for p in (config, extra) if p.is_file()]
    reservations = [r for r in reservations if r['gpu'] == gpu]
    if not reservations:
        return True
    for reservation in reservations:
        released = 0
        if reservation.get('releasing_job'):
            rows = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid,used_memory',
                                           '--format=csv,noheader,nounits'], text=True).splitlines()
            for row in rows:
                pid, used = row.split(', ')
                if reservation['releasing_job'].encode() in command_line(pid):
                    released += int(used)
        if free + released < reservation['free_mib'] + 450:
            return False
    return True


def native_headroom(gpu, free):
    """Reserve each pending native job on a card it is allowed to use."""
    fleet = Path('/mnt/nvme/sliders/studio-cycle28-fleet-20261206')
    if not fleet.is_dir():
        return True
    projected = [int(v) for v in subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).split()]
    for path in (fleet/'checks').glob('*.gpu.json'):
        active = read(path)
        if active.get('status') != 'running' or 'index' not in active:
            continue
        card = active['index']
        if card == gpu:
            processes = subprocess.check_output(['nvidia-smi','-i',str(card),'--query-compute-apps=pid,used_memory',
                                                 '--format=csv,noheader,nounits'], text=True).splitlines()
            allocated = sum(int(r.split(',')[1]) for r in processes if r.split(',')[0].strip() == str(active['pid']))
            if free < max(0, active['admission_mib'] - allocated) + 450:
                return False
        projected[card] = max(projected[card], active['start_free_mib'] - 450 * 3)
    for path in (fleet/'proof-queue').glob('*.json'):
        pending = read(path)
        allowed = pending.get('cards', [0, 1])
        if gpu not in allowed or (fleet/'checks'/(pending['job']+'.gpu.json')).exists():
            continue
        # A dedicated-card proof can never fall back to the other card.
        alternatives = [projected[i] for i in allowed if i != gpu]
        best_other = max(alternatives, default=-1)
        threshold = pending['free_mib']
        if projected[gpu] >= best_other and best_other < threshold and projected[gpu] < threshold + 450:
            return False
    return True


def existing_workers(root):
    workers = {}
    for proc in Path('/proc').glob('[0-9]*'):
        args = command_line(proc.name)
        if not any(a.endswith(b'/research/paired-transfer/effect_trials.py') for a in args) or b'--output' not in args:
            continue
        path = Path(args[args.index(b'--output') + 1].decode())
        if path.is_relative_to(root):
            workers[path] = (proc.name, args)
    return workers


def main(root):
    import local_spectral_transfer as study
    study.protocol(root)
    originals = existing_workers(root)
    print('Adopting existing fits:', {str(p): pid for p, (pid, _) in originals.items()}, flush=True)
    launch = study.launch_fit

    def bounded(command, gpu, env, log, *, can_start):
        path = Path(command[command.index('--output') + 1])
        if path in originals:
            pid, args = originals[path]
            while command_line(pid) == args:
                time.sleep(2)
            if path.exists() or path.with_suffix('.diverged.json').exists():
                return
            raise RuntimeError(f'Adopted process {pid} exited without a result: {path}')
        launch(command, gpu, env, log,
               can_start=lambda g, free: guard(root/'gpu-reservation.json', g, free) and native_headroom(g, free))

    study.launch_fit = bounded
    study.run(root)


if __name__ == '__main__':
    main(Path(sys.argv[1]))

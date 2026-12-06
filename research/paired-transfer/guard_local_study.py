"""Add an external native GPU reservation to the registered toy launcher's admissions."""
from pathlib import Path
import subprocess
import sys
import time

import local_spectral_transfer as study
from reachability_screen import read


def command_line(pid):
    try:
        return Path('/proc', str(pid), 'cmdline').read_bytes().split(b'\x00')
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return []


def guard(config, gpu, free):
    if not config.is_file():
        return True
    reservation = read(config)
    if gpu != reservation['gpu']:
        return True
    rows = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid,used_memory',
                                    '--format=csv,noheader,nounits'], text=True).splitlines()
    released = 0
    for row in rows:
        pid, used = row.split(', ')
        if reservation['releasing_job'].encode() in command_line(pid):
            released += int(used)
    return free + released >= reservation['free_mib'] + 450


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
               can_start=lambda g, free: guard(root/'gpu-reservation.json', g, free) and can_start(g, free))

    study.launch_fit = bounded
    study.run(root)


if __name__ == '__main__':
    main(Path(sys.argv[1]))

"""Dispatch registered fit commands to spare capacity while native Studio jobs run."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from guard_local_study import command_line, existing_workers, guard, native_headroom


LIMITS = (8, 7)
TOTAL = 10
GPU_MARGIN = 450


def query(kind, fields, card=None):
    args = ['nvidia-smi'] + ([] if card is None else ['-i',str(card)])
    result = subprocess.check_output([*args,'--query-'+kind+'='+','.join(fields),
                                      '--format=csv,noheader,nounits'],text=True)
    return [row.split(', ') for row in result.splitlines() if row.strip()]


FIT_SCRIPTS = ('effect_trials.py', 'original_weight_match.py')


def fit_script(args):
    return next((a for a in args if a.endswith(tuple('/research/paired-transfer/' + name for name in FIT_SCRIPTS))), None)


def gpu_budget(args):
    if '--gpu-budget-mib' in args:
        budget = int(args[args.index('--gpu-budget-mib') + 1])
        if budget < GPU_MARGIN:
            raise ValueError('Original response fit did not reserve sufficient GPU memory')
        return budget
    return GPU_MARGIN


def capacity():
    cards = {uid:(int(i),int(free)) for i,uid,free in query('gpu', ('index','uuid','memory.free'))}
    counts = [0,0]
    claimed = [0,0]
    for uid,pid,used in query('compute-apps', ('gpu_uuid','pid','used_memory')):
        args = [os.fsdecode(a) for a in command_line(pid)]
        if uid in cards and fit_script(args):
            card = cards[uid][0]
            counts[card] += 1
            # CUDA can report a small context before the model tensors arrive.
            claimed[card] += max(0, gpu_budget(args) - int(used))
    free = dict(cards.values())
    with Path('/proc/meminfo').open() as file:
        host_mib = next(int(line.split()[1])//1024 for line in file if line.startswith('MemAvailable:'))
    return counts,free,claimed,host_mib


def dispatch(command, preferred, env, log, reservation, ledger):
    locks = Path(os.environ['XDG_RUNTIME_DIR'])/'anima-toy-admission'
    locks.mkdir(exist_ok=True)
    floor = int(os.environ['ANIMA_TOY_GPU_RESERVE_MIB'])
    if floor != 10500:raise ValueError('Expected native-preserving VRAM floor')
    cost = gpu_budget(command)
    script = Path(fit_script(command))
    child = None
    while child is None:
        with (locks/'machine').open('a') as global_lock:
            fcntl.flock(global_lock,fcntl.LOCK_EX)
            counts,free,claimed,host = capacity()
            if sum(counts)<TOTAL and host>=20*1024:
                candidates=sorted(range(2),key=lambda g:(counts[g],g!=preferred))
                for g in candidates:
                    if counts[g]>=LIMITS[g] or free[g]-claimed[g]<floor+cost:continue
                    with (locks/str(g)).open('a') as lock:
                        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:continue
                        counts,free,claimed,host=capacity()
                        usable=free[g]-claimed[g]
                        if (counts[g]>=LIMITS[g] or sum(counts)>=TOTAL or usable<floor+cost
                                or host<20*1024 or not guard(reservation,g,usable-cost+GPU_MARGIN)
                                or not native_headroom(g,usable-cost+GPU_MARGIN)):continue
                        assigned = dict(env,CUDA_VISIBLE_DEVICES=str(g),ANIMA_TOY_MAX_ACTIVE_FITS=str(LIMITS[g]))
                        child=subprocess.Popen(command,cwd=script.parents[2],env=assigned,stdout=log,stderr=log)
                        recorded=None
                        while child.poll() is None:
                            allocation={int(p):mib for p,mib in query('compute-apps',('pid','used_memory'),card=g)}
                            if child.pid in allocation:
                                recorded=allocation[child.pid];break
                            time.sleep(.35)
                        with ledger.open('a') as file:
                            item=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),gpu=g,pid=child.pid,
                                      prior_counts=counts,free_mib_before=free[g],reserved_fit_mib=cost,unallocated_toy_budget_mib=claimed[g],host_mib_before=host,
                                      cuda_mib_at_admission=recorded,output=command[command.index('--output')+1])
                            file.write(json.dumps(item)+'\n')
                        break
        if child is None:time.sleep(2)
    if child.wait():raise subprocess.CalledProcessError(child.returncode,command)


def main(root,original,source,mode):
    import local_spectral_transfer
    import reachability_screen
    inherited=existing_workers(root)
    print('Existing fit PIDs', {str(p):v[0] for p,v in inherited.items()}, flush=True)
    def launch(command,preferred,env,log,*,can_start):
        path=Path(command[command.index('--output')+1]);failed=path.with_suffix('.diverged.json')
        if path in inherited:
            pid,argv=inherited[path]
            while command_line(pid)==argv:time.sleep(2)
            if not (path.exists() or failed.exists()):raise RuntimeError(f'Adopted fit {pid} exited without a receipt at {path}')
        if path.exists() or failed.exists():return
        dispatch(command,preferred,env,log,original/'gpu-reservation.json',original.parent/'gpu-admissions.jsonl')
    reachability_screen.launch_fit=launch
    local_spectral_transfer.native_headroom=native_headroom
    if mode=='spectral':
        import confirm_local_spectral
        confirm_local_spectral.launch_fit=launch
        confirm_local_spectral.register(root,original)
        confirm_local_spectral.run(root,original)
    else:
        os.environ['PYTHONPATH']=str(source.parents[1])+os.pathsep+os.environ.get('PYTHONPATH','')
        sys.path.insert(0,str(source))
        from even_neutral_study import execute
        execute(root,Path(__file__).resolve().parent,original/'gpu-reservation.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('spectral','feature'));p.add_argument('root',type=Path)
    p.add_argument('discovery',type=Path);p.add_argument('source',type=Path);a=p.parse_args()
    main(a.root,a.discovery,a.source,a.mode)

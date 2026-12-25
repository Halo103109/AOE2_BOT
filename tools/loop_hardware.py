"""What this machine offers for one fit, and careful settings for it. Reads only, starts nothing.

    python -m tools.loop_hardware [--study STUDY] [--heads clone value] [--path DIR]

Cores, memory, disk, GPU, Python, Torch and CUDA are read from the running system. No tensor is made,
no CUDA context is opened and no session is requested. Without a GPU it says so.

The advice comes from the free memory and from the assumed needs below. They are cautious guesses and
no measurement. The batch size belongs to the registered study. A machine that cannot hold it needs
another machine, or a new plan with a registration of its own.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

GIB = 1 << 30
HEADS = ('clone', 'value', 'q')
# Assumed, not measured: kept free for the system, and used by one head or one simulator process.
RAM_KEPT, RAM_HEAD, RAM_GAME = 2*GIB, 3*GIB, 2*GIB
GPU_KEPT, GPU_HEAD = GIB, 2*GIB
GPU_BUSY = GIB          # more than this in use before a fit means that something else runs there
DISK = 5*GIB
LIMITS = ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes')
USED = ('/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory/memory.usage_in_bytes')
FIELDS = ('name', 'driver_version', 'memory.total', 'memory.used')


def _number(paths):
    for path in paths:
        try:
            return int(Path(path).read_text())
        except (OSError, ValueError):       # absent, or 'max'
            continue
    return None


def memory():
    """Total and available bytes. A container limit counts if it is smaller than the machine."""
    try:
        rows = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        total, free = (int(rows[k].split()[0])*1024 for k in ('MemTotal', 'MemAvailable'))
    except (OSError, KeyError, ValueError):
        return dict(total=None, available=None)
    limit, used = _number(LIMITS), _number(USED)
    if limit is not None and limit < total:
        total, free = limit, min(free, limit-(used or 0))
    return dict(total=total, available=max(0, free))


def cores():
    usable = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    return dict(logical=os.cpu_count(), usable=usable)


def gpus():
    """What nvidia-smi reports, or an empty list."""
    try:
        text = subprocess.run(['nvidia-smi', f'--query-gpu={",".join(FIELDS)}', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, timeout=30, check=True).stdout
        rows = [[v.strip() for v in line.split(',')] for line in text.splitlines() if line.strip()]
        return [dict(name=n, driver=d, total=int(t) << 20, used=int(u) << 20) for n, d, t, u in rows]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def torch_build():
    try:
        import torch
    except ImportError:
        return dict(version=None, cuda=None, cuda_available=False)
    return dict(version=str(torch.__version__), cuda=torch.version.cuda, cuda_available=bool(torch.cuda.is_available()))


def facts(path='.'):
    disk = shutil.disk_usage(path)
    return dict(python=platform.python_version(), system=platform.platform(), cpu=cores(), memory=memory(), gpus=gpus(),
                torch=torch_build(), disk=dict(path=str(Path(path).resolve()), total=disk.total, free=disk.free))


def advice(found, heads=HEADS, learner=None):
    """Settings for one fit on one GPU, with every reason that speaks against a start."""
    learner = learner or dict(device='cuda', batch=None)
    ram, cpu, stop = found['memory']['available'], found['cpu']['usable'] or 1, []
    room = dict(heads=len(heads), cpu=cpu)
    if ram is None:
        stop.append('memory-unknown')
    else:
        room['memory'] = max(0, ram-RAM_KEPT)//RAM_HEAD
    if found['torch']['version'] is None:
        stop.append('no-torch')
    if learner['device'] == 'cuda':
        if not found['torch']['cuda_available'] or not found['gpus']:
            stop.append('no-cuda')
        else:
            first = found['gpus'][0]        # the fit uses the default device only
            room['gpu'] = max(0, first['total']-first['used']-GPU_KEPT)//GPU_HEAD
            if first['used'] > GPU_BUSY:
                stop.append('gpu-in-use')
    if found['disk']['free'] < DISK:
        stop.append('little-disk')
    parallel = min(room.values())
    stop += [f'too-little-{k}' for k in ('memory', 'gpu') if room.get(k) == 0]
    return dict(start=not stop, against=stop, parallel_heads=max(1, parallel) if not stop else 0,
                limited_by=sorted(k for k, v in room.items() if v == parallel),
                batch=dict(registered=learner['batch'], use=learner['batch'], fixed=True),
                # Only for playing games. The fit of recorded data starts no simulator.
                simulator_workers=max(1, min(cpu-1, max(0, (ram or 0)-RAM_KEPT)//RAM_GAME)),
                gpu_sessions=1, assumed=dict(ram_per_head=RAM_HEAD, gpu_per_head=GPU_HEAD, measured=False))


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m tools.loop_hardware', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--study', type=Path, help='frozen study, for its registered device and batch')
    parser.add_argument('--heads', nargs='+', choices=HEADS, default=list(HEADS))
    parser.add_argument('--path', type=Path, default=Path('.'), help='a folder on the disk to be used')
    a = parser.parse_args(argv)
    learner = None
    if a.study is not None:
        from training.loop.archive import read
        learner = read(a.study/'protocol.json.gz')['plan']['learner']
    found = facts(a.path)
    print(json.dumps(dict(found, advice=advice(found, a.heads, learner)), indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())

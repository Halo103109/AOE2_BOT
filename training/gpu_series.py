"""Reusable bounded, sequential multi-seed GPU fitting with explicitly typed JSON exports."""
import hashlib
import math
from pathlib import Path
import time
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from training.ppo import smoke, write_json

ROOT = Path(__file__).resolve().parents[1]


def digest(paths):
    h = hashlib.sha256()
    for rel in sorted(paths):
        h.update(rel.encode()+b'\0')
        h.update((ROOT/rel).read_bytes().replace(b'\r\n', b'\n'))
    return h.hexdigest()


def run_one(job_type, folder, device, seed, batch, target, interval=40):
    job = job_type(seed, batch, device)
    folder.mkdir(exist_ok=True, parents=True)
    checkpoint = folder/'checkpoint.pt'
    if checkpoint.is_file():
        job.restore(folder)
    if job.iteration > target:
        raise ValueError('run is beyond the target')
    resumed = job.iteration
    t0 = time.monotonic()
    status = folder/'progress.json'
    state = dict(config=job.config, step=resumed, resumed=resumed, target=target, phase='running',
                 games=resumed*batch, updated=time.time())
    write_json(status, state)
    try:
        while job.iteration < target:
            job.update()
            step = job.iteration
            if step % interval == 0 or step in (1, target):
                if not torch.isfinite(job.w).all():
                    raise FloatingPointError('nonfinite parameters')
                if not all(math.isfinite(x) for x in job.metrics[-1].values()):
                    raise FloatingPointError('nonfinite metrics')
                job.save(folder)
                fps = (step-resumed)*batch/(time.monotonic()-t0)
                eta = (target-step)*batch/fps
                state.update(step=step, games=step*batch, last=job.metrics[-1],
                             games_s=fps, eta_s=eta, updated=time.time(),
                             peak_mib=torch.cuda.max_memory_allocated()//(1024**2))
                write_json(status, state)
                print('PROGRESS', seed, f'{step}/{target}', round(fps), 'games/s, ETA', round(eta),
                      's, loss', round(job.metrics[-1]['loss'], 4), flush=True)
        copy = job_type(seed, batch, device)
        copy.restore(folder)
        if (not torch.equal(job.w, copy.w) or copy.iteration != target
                or not torch.isfinite(job.w).all() or job.metrics != copy.metrics):
            raise RuntimeError('final checkpoint does not reproduce actor and trajectory')
        actor = dict(config=job.config, features=job.features, actions=job.actions,
                     weights=job.w.detach().cpu().tolist(), scale=job.scale)
        write_json(folder/'actor.json', actor)
        write_json(folder/'metrics.json', job.metrics)
        state.update(phase='completed', checkpoint_verified=True, updated=time.time())
        write_json(status, state)
        print('VERIFIED', seed, job.iteration, state['games'], flush=True)
    except BaseException as error:
        state.update(phase='failed', updated=time.time(), error=str(error)[:256])
        write_json(status, state)
        raise


def run_series(name, job_type, seeds, batch, target, preflight):
    if not torch.cuda.is_available():
        raise RuntimeError('No GPU attached. Check the active Colab runtime.')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print('GPU', name, torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda, flush=True)
    preflight('cuda')
    smoke('cuda', job_type)
    root = Path(name)
    bundle = root.with_suffix('.zip')
    for i, seed in enumerate(seeds):
        run_one(job_type, root/str(seed), 'cuda', seed, batch, target)
        temp = bundle.with_suffix('.part')
        with ZipFile(temp, 'w', ZIP_DEFLATED) as z:
            for key in seeds[:i+1]:
                for part in ('progress.json', 'metrics.json', 'actor.json', 'checkpoint.pt'):
                    file = root/str(key)/part
                    z.write(file, file.relative_to(root).as_posix())
        temp.replace(bundle)
    print('READY', bundle.name, bundle.stat().st_size, hashlib.sha256(bundle.read_bytes()).hexdigest(),
          flush=True)

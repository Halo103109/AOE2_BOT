"""Bounded, paired optimal stopping and one-shot training with held-out simulator seeds."""
import copy
import json
from pathlib import Path
import tempfile
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from torch import nn

from training.stopping import (ARCH, BATCH, SEEDS, TARGET, TRAIN, VERSION, WARM, dataset_id,
                               fingerprint, forward, training_set, validate)
from training.raid_world import World, draw


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def net(kind):
    a, b, c, d = ARCH[kind]
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c), nn.SiLU(), nn.Linear(c, d))


class Dataset:
    def __init__(self, arrays, device):
        self.device = device
        self.key = dataset_id(arrays)
        self.x, u, old = (torch.tensor(x, device=device, dtype=torch.float32) for x in arrays)
        self.n = len(self.x)
        self.armed = self.x[:, :, 9] > 0
        self.plan = (u-u[:, :1])/100
        self.reward = (u[:, 1:]-u[:, :-1])/100
        self.teacher_plan = old-old[:, :1]
        future = old.flip(1).cummax(dim=1).values.flip(1)[:, 1:]
        self.teacher_stop = future-old[:, :-1]


class Pair:
    def __init__(self, data, seed, batch=BATCH, warm=WARM):
        self.data, self.seed, self.batch, self.warm = data, seed, batch, warm
        self.config = dict(seed=seed, batch=batch, version=VERSION, source=fingerprint(), dataset=data.key,
                           warm_steps=warm, starts=data.n, torch=str(torch.__version__), device=data.device)
        torch.manual_seed(seed)
        self.policy = nn.ModuleDict({k: net(k) for k in ARCH}).to(data.device)
        self.target = copy.deepcopy(self.policy['stop']).requires_grad_(False)
        self.optim = torch.optim.Adam(self.policy.parameters(), lr=.0025)
        self.rng = torch.Generator(device=data.device).manual_seed(seed+100000)
        self.step = 0
        self.history = []

    def update(self):
        data = self.data
        warm = self.step < self.warm
        ids = torch.randint(data.n, (self.batch,), generator=self.rng, device=data.device)
        x = data.x[ids]
        direct = self.policy['plan'](x[:, 0])
        advantage = self.policy['stop'](x[:, :-1]).squeeze(-1)
        armed = data.armed[ids]
        if warm:
            one_target, more = data.teacher_plan[ids], data.teacher_stop[ids]
        else:
            one_target = data.plan[ids]
            with torch.no_grad():
                future = self.target(x[:, 1:]).squeeze(-1).clamp_min(0)
                future[:, -1] = 0
                more = data.reward[ids]+future*armed[:, 1:]
        a = (direct-one_target).square().mean()
        b = ((advantage-more).square()*armed[:, :-1]).sum()/armed[:, :-1].sum().clamp_min(1)
        loss = a+b
        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        for head in self.policy.values():
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.)
        self.optim.step()
        self.step += 1
        with torch.no_grad():
            if self.step == self.warm:
                self.target.load_state_dict(self.policy['stop'].state_dict())
            elif not warm:
                for dst, src in zip(self.target.parameters(), self.policy['stop'].parameters()):
                    dst.lerp_(src, .04)
        if self.step == 1 or self.step % 20 == 0:
            values = torch.stack((loss, a, b)).detach().cpu().numpy()
            if not np.isfinite(values).all():
                raise RuntimeError('nonfinite loss')
            self.history.append(dict(step=self.step, stage='teacher' if warm else 'field',
                                     loss=float(values[0]), plan=float(values[1]), stop=float(values[2])))

    def save(self, root):
        tmp = root/'checkpoint.tmp'
        torch.save(dict(config=self.config, policy=self.policy.state_dict(), target=self.target.state_dict(),
                        step=self.step, history=self.history, opt=self.optim.state_dict(),
                        rng=self.rng.get_state()), tmp)
        tmp.replace(root/'checkpoint.pt')

    def load(self, root, smoke_only=False):
        # Legacy CPU checks read only a file just created in TemporaryDirectory.
        options = {} if smoke_only and str(torch.__version__).startswith('1.') else {'weights_only': True}
        package = torch.load(root/'checkpoint.pt', map_location=self.data.device, **options)
        if package['config'] != self.config:
            raise ValueError('incompatible dataset, device or training run')
        self.policy.load_state_dict(package['policy'])
        self.target.load_state_dict(package['target'])
        self.optim.load_state_dict(package['opt'])
        self.rng.set_state(package['rng'].cpu())
        self.step, self.history = package['step'], package['history']

    @torch.no_grad()
    def export(self):
        model = {k: v.detach().cpu().numpy() for k, v in self.policy.state_dict().items()}
        validate(model)
        probe = self.data.x[:48].contiguous()
        arrays = dict(model, probe=probe.cpu().numpy())
        error = 0.
        for kind in ARCH:
            expected = self.policy[kind](probe).cpu().numpy()
            actual = forward(model, kind, arrays['probe'])
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-5)
            error = max(error, float(np.abs(actual-expected).max()))
            arrays['expected_'+kind] = expected
        return arrays, error


def equal(a, b):
    if (a.history != b.history or a.step != b.step or not torch.equal(a.rng.get_state(), b.rng.get_state())
            or not all(torch.equal(x, y) and bool(torch.isfinite(x).all())
                       for x, y in zip(list(a.policy.parameters())+list(a.target.parameters()),
                                       list(b.policy.parameters())+list(b.target.parameters())))):
        raise RuntimeError('resume or checkpoint verification failed')


def smoke(device):
    """Check histories, equal seeds and recovery across the transition to TD learning."""
    scene = draw(15, 890110, 'choke', True, 'far')
    a, b = World(scene, 6), World(scene, 18)
    for case in (a, b):
        case.simulate(record=True, verify=True)
    np.testing.assert_array_equal(a.records[:4], b.records[:4])
    data = Dataset(training_set(8, 890200, False), device)
    continuous = Pair(data, 90, 64, 3)
    for _ in range(9):
        continuous.update()
    split = Pair(data, 90, 64, 3)
    for _ in range(5):
        split.update()
    with tempfile.TemporaryDirectory() as tmp:
        split.save(Path(tmp))
        resumed = Pair(data, 90, 64, 3)
        resumed.load(Path(tmp), smoke_only=True)
        for _ in range(4):
            resumed.update()
    equal(continuous, resumed)
    _, error = continuous.export()
    print('VERIFIED PREFIX AND RESUME', device, 'max NumPy difference', error,
          'source', fingerprint(), flush=True)


def fit(folder, dataset, seed):
    folder.mkdir(exist_ok=True, parents=True)
    pair = Pair(dataset, seed)
    if (folder/'checkpoint.pt').exists():
        pair.load(folder)
    start, t0 = pair.step, time.monotonic()
    progress = folder/'progress.json'
    status = dict(step=start, resumed=start, target=TARGET, config=pair.config,
                  phase='running', updated=time.time())
    write(progress, status)
    try:
        while pair.step < TARGET:
            pair.update()
            if pair.step == 1 or pair.step % 100 == 0:
                pair.save(folder)
                step = pair.step
                rate = (step-start)*BATCH/(time.monotonic()-t0)
                status.update(step=step, samples=step*BATCH, samples_s=rate, last=pair.history[-1],
                              eta_s=(TARGET-step)*BATCH/rate, updated=time.time(),
                              peak_mib=torch.cuda.max_memory_allocated()//(1024**2))
                write(progress, status)
                print('FIT', seed, f'{step}/{TARGET}', 'loss', round(pair.history[-1]['loss'], 5),
                      'ETA', round(status['eta_s']), flush=True)
        restored = Pair(dataset, seed)
        restored.load(folder)
        equal(pair, restored)
        weights, err = restored.export()
        if pair.step != TARGET:
            raise ValueError('wrong target')
        np.savez_compressed(folder/'weights.npz', **weights)
        write(folder/'actor.json', dict(config=pair.config, network=ARCH, max_error=err))
        write(folder/'metrics.json', pair.history)
        status.update(step=pair.step, samples=pair.step*BATCH, last=pair.history[-1], phase='completed',
                      checkpoint_verified=True, updated=time.time(), max_error=err)
        write(progress, status)
        print('VERIFIED', seed, pair.step, 'export error', err, flush=True)
    except BaseException as exc:
        status.update(phase='failed', error=str(exc)[:256], updated=time.time())
        write(progress, status)
        raise


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('a single GPU runtime is required')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print('GPU', torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda, flush=True)
    smoke('cuda')
    root = Path('field-stop')
    root.mkdir(exist_ok=True)
    # Data are generated once per runtime, reused across all seed fits.
    cache = root/('examples-'+fingerprint()+'.npz')
    if not cache.exists():
        x, utility, teacher = training_set()
        tmp = cache.with_suffix('.part')
        with tmp.open('wb') as stream:
            np.savez(stream, x=x, utility=utility, teacher=teacher)
        tmp.replace(cache)
    with np.load(cache, allow_pickle=False) as f:
        data = Dataset(tuple(f[k] for k in ('x', 'utility', 'teacher')), 'cuda')
    if data.n != TRAIN*12:
        raise ValueError('dataset size mismatch')
    print('READY DATA', data.n, data.key, flush=True)
    for i, seed in enumerate(SEEDS):
        fit(root/str(seed), data, seed)
        with ZipFile(root.with_suffix('.part'), 'w', ZIP_DEFLATED) as z:
            for s in SEEDS[:i+1]:
                for name in ('actor.json', 'progress.json', 'metrics.json', 'weights.npz', 'checkpoint.pt'):
                    z.write(root/str(s)/name, f'{s}/{name}')
        root.with_suffix('.part').replace(root.with_suffix('.zip'))
    print('COMPLETE', len(SEEDS), 'fits', flush=True)


if __name__ == '__main__':
    main()

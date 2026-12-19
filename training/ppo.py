"""Single-device, fixed-budget PPO with a linear PER-compatible actor and train-only critic."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from torch import nn

from training.campaign import Campaign, DATA, EXP, PERIOD, STEPS
from training.campaign_tensor import TensorCampaign
from training.production import ACTIONS, LABELS, SCALE, warm_start

# Two duel batches, then three team configurations. Each row specifies the
# entire layout of a batch. Each game samples a seat without a fixed role.
CURRICULUM = ((1, 2), (1, 1, 2), (1, 2), (1, 2, 1, 2), (1, 2, 3))
SEEDS = (6101, 6201, 6301, 6401, 6501)
UPDATES = 320
BATCH = 2048


def fingerprint():
    h = hashlib.sha256()
    for path in [DATA/'inputs.json', EXP/'counters-v1/policy.json'] + [
            Path(__file__).with_name(name) for name in
            ('production.py', 'campaign.py', 'campaign_tensor.py', 'ppo.py')]:
        h.update(path.name.encode())
        h.update(path.read_bytes().replace(b'\r\n', b'\n'))
    return h.hexdigest()


def write_json(path, data):
    staged = path.with_suffix('.tmp')
    staged.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    staged.replace(path)


def initial(seed, it, batch):
    rng = np.random.default_rng([seed, it])
    teams = CURRICULUM[(it-1) % len(CURRICULUM)]
    env = Campaign(batch, rng.integers(2**31), teams=teams)
    # Vary available gathering between games. Within a game every player
    # starts with the same income stream, including a possible gold shortage.
    multiplier = rng.uniform(.7, 1.2, size=(batch, 1, 3))
    multiplier[rng.random(batch) < .25, 0, 2] *= .15
    env.flow *= np.tile(multiplier, (len(teams), 1, 1))
    seats = rng.integers(len(teams), size=batch)
    return env, seats*batch+np.arange(batch), rng


class Learner:
    def __init__(self, seed, batch, device):
        if seed < 0 or batch < 8 or batch % 8:
            raise ValueError('seed >= 0, batch divisible by eight')
        self.seed, self.batch, self.device = seed, batch, device
        self.config = dict(version='production-ppo-v3', seed=seed, batch=batch,
                           source=fingerprint(), torch=str(torch.__version__), device=str(device))
        torch.manual_seed(seed)
        self.prior = torch.tensor(warm_start(), device=device, dtype=torch.float32)
        self.w = nn.Parameter(self.prior.clone())
        # The critic alone sees the time to contact and time remaining.
        self.critic = nn.Sequential(nn.Linear(len(LABELS)+2, 64), nn.Tanh(),
                                    nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1)).to(device)
        self.opt = torch.optim.Adam([{'params': [self.w], 'lr': .012},
                                     {'params': self.critic.parameters(), 'lr': .003}])
        self.pool = [self.prior]
        self.iteration = 0
        self.times = torch.tensor(
            [(1-t/STEPS, (PERIOD-t % PERIOD)/PERIOD) for t in range(STEPS)],
            device=device, dtype=torch.float32)
        self.metrics = []

    def save(self, folder):
        state = {'config': self.config, 'actor': self.w.detach(), 'critic': self.critic.state_dict(),
                 'iteration': self.iteration, 'pool': self.pool, 'optim': self.opt.state_dict(),
                 'metrics': self.metrics}
        temp = folder/'checkpoint.tmp'
        torch.save(state, temp)
        temp.replace(folder/'checkpoint.pt')

    def restore(self, folder, *, trusted_smoke=False):
        if trusted_smoke:
            # Only for an in-process test's own temporary directory under PyTorch 1.8.
            state = torch.load(folder/'checkpoint.pt', map_location=self.device)
        else:
            state = torch.load(folder/'checkpoint.pt', map_location=self.device, weights_only=True)
        if state['config'] != self.config:
            raise ValueError('training configuration, code or source data changed')
        with torch.no_grad():
            self.w.copy_(state['actor'])
        self.critic.load_state_dict(state['critic'])
        self.pool = state['pool']
        self.iteration = state['iteration']
        self.opt.load_state_dict(state['optim'])
        self.metrics = state['metrics']

    @torch.no_grad()
    def scenario(self, it):
        cpu, focus, rng = initial(self.seed, it, self.batch)
        return TensorCampaign(cpu, self.device), focus, rng

    @torch.no_grad()
    def rollout(self, it):
        env, focus, rng = self.scenario(it)
        old = self.pool[rng.integers(len(self.pool))]
        # Rebuild all random streams per update, so interrupted runs replay
        # the next environment and action draws without advancing other jobs.
        generator = torch.Generator(device=self.device).manual_seed(int(rng.integers(2**50)))
        u = torch.rand((STEPS, env.size, len(ACTIONS)), generator=generator, device=self.device)
        gumbel = -(-u.clamp_min(1e-7).log()).log()
        focus = torch.tensor(focus, device=self.device, dtype=torch.long)
        pool_id = (env.games % 8) // 2
        own = torch.zeros(env.size, dtype=torch.bool, device=self.device)
        own[focus] = True
        frozen = ~own & (pool_id < 2)
        fixed_actor = torch.cat((self.w, self.prior, old), dim=1)
        records = []
        for t in range(STEPS):
            x, legal = env.features(), env.legal()
            current, initial_logits, history = (x @ fixed_actor).chunk(3, dim=1)
            other = torch.where((pool_id == 0)[:, None], env.baseline(), initial_logits)
            other = torch.where((pool_id == 2)[:, None], history, other)
            logits = torch.where((own | (pool_id == 3))[:, None], current, other)
            noises = gumbel[t].masked_fill(frozen[:, None], 0)
            action = (logits + noises).masked_fill(~legal, -1e9).argmax(dim=1)
            reward = env.step(action)
            records.append((x[focus], legal[focus], action[focus], current[focus], reward[focus].float()))
        data = tuple(torch.stack(seq) for seq in zip(*records))
        return data

    def update(self):
        it = self.iteration + 1
        x, legal, actions, old_logits, reward = self.rollout(it)
        times = self.times[:, None, :].expand(-1, self.batch, -1)
        cx = torch.cat((x, times), dim=2)
        with torch.no_grad():
            old_logp = old_logits.masked_fill(~legal, -1e9).log_softmax(2)
            selected = old_logp.gather(2, actions.unsqueeze(-1)).squeeze(-1)
            v = self.critic(cx).squeeze(-1)
            adv = torch.zeros_like(reward)
            gae, tail = 0., 0.
            for t in range(STEPS-1, -1, -1):
                gae = reward[t] + .98*tail - v[t] + (.98*.95)*gae
                adv[t] = gae
                tail = v[t]
            target = v + adv
            adv = (adv-adv.mean()) / (adv.std()+1e-6)

        for _ in range(3):
            logp = (x @ self.w).masked_fill(~legal, -1e9).log_softmax(2)
            lp = logp.gather(2, actions.unsqueeze(-1)).squeeze(-1)
            ratio = (lp - selected).exp()
            gain = torch.minimum(ratio*adv, ratio.clamp(.8, 1.2)*adv).mean()
            critic_loss = (self.critic(cx).squeeze(-1)-target).square().mean()
            entropy = -(logp.exp()*logp).sum(2).mean()
            loss = -gain + .25*critic_loss - .01*entropy
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.)
            self.opt.step()
        self.iteration = it
        if it % 20 == 0:
            self.pool.append(self.w.detach().clone())
        if it == 1 or it % 10 == 0:
            stats = torch.stack((loss, entropy, reward.mean()*STEPS, critic_loss)).detach().cpu().tolist()
            if not all(math.isfinite(z) for z in stats):
                raise FloatingPointError('nonfinite training statistics')
            self.metrics.append(dict(step=it, loss=stats[0], entropy=stats[1],
                                     sampled_margin=stats[2], value_mse=stats[3]))


def smoke(device, learner=Learner):
    """Check interrupted vs continuous PPO from identical initial conditions."""
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as temp:
        root = Path(temp)
        whole = learner(910, 64, device)
        for _ in range(6):
            whole.update()
        split = learner(910, 64, device)
        for _ in range(2):
            split.update()
        split.save(root)
        restored = learner(910, 64, device)
        restored.restore(root, trusted_smoke=str(torch.__version__).startswith('1.'))
        for _ in range(4):
            restored.update()
        checks = [(whole.w, restored.w)] + list(zip(whole.critic.parameters(), restored.critic.parameters()))
        max_error = max(float((a-b).abs().max()) for a, b in checks)
        if max_error != 0 or not all(torch.isfinite(a).all() for a, _ in checks):
            raise RuntimeError(f'checkpoint drift {max_error}')
        print('PPO RESUME PARITY', device, 'max error', max_error, flush=True)


def fit(root, seed, batch, updates, device, interval=40, learner=Learner):
    job = learner(seed, batch, device)
    root.mkdir(parents=True, exist_ok=True)
    if (root/'checkpoint.pt').is_file():
        job.restore(root)
        if job.iteration > updates:
            raise ValueError('checkpoint beyond requested target')
    start = job.iteration
    clock = time.monotonic()
    status = dict(config=job.config, step=start, target=updates, phase='running', resumed=start)
    path = root/'progress.json'
    write_json(path, status)
    try:
        while job.iteration < updates:
            job.update()
            step = job.iteration
            if step % interval == 0 or step == updates or step == 1:
                job.save(root)
                elapsed = time.monotonic()-clock
                rate = (step-start)*batch/elapsed
                remaining = (updates-step)*batch/rate
                status.update(step=step, games=step*batch, last=job.metrics[-1],
                              updated=time.time(), games_s=rate, eta_s=remaining)
                write_json(path, status)
                print('PPO', seed, f'{step}/{updates}', round(rate), 'games/s, ETA',
                      round(remaining), 's, entropy', round(status['last']['entropy'], 4), flush=True)
        check = learner(seed, batch, device)
        check.restore(root)
        if not torch.equal(job.w, check.w) or not torch.isfinite(job.w).all():
            raise RuntimeError('checkpoint verification failed')
        write_json(root/'actor.json', dict(config=job.config, features=LABELS, actions=ACTIONS,
                                          weights=job.w.detach().cpu().tolist(), scale=SCALE))
        write_json(root/'metrics.json', job.metrics)
        status.update(phase='completed', checkpoint_verified=True, step=job.iteration,
                      games=job.iteration*batch, updated=time.time())
        write_json(path, status)
    except BaseException as e:
        status.update(phase='failed', updated=time.time(), error=str(e)[:256])
        write_json(path, status)
        raise


def train_gpu(folder='ppo-production', *, learner=Learner, seeds=SEEDS,
              batch=BATCH, updates=UPDATES):
    from training.check_tensor import verify
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the full job')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print('PPO GPU', torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda, flush=True)
    verify('cuda')
    smoke('cuda', learner)
    root = Path(folder)
    for seed in seeds:
        fit(root/str(seed), seed, batch, updates, 'cuda', learner=learner)
        print('PPO VERIFIED', seed, flush=True)
        z = root.with_suffix('.zip')
        with ZipFile(z, 'w', ZIP_DEFLATED) as bundle:
            for model in root.glob('*/*'):
                if model.suffix in ('.json', '.pt'):
                    bundle.write(model, model.relative_to(root).as_posix())
    print('PPO READY', z, z.stat().st_size, hashlib.sha256(z.read_bytes()).hexdigest(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true', help='perform only a local CPU smoke test')
    if p.parse_args().check:
        torch.set_num_threads(1)
        smoke('cpu')
    else:
        train_gpu()

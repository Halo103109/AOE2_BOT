"""PPO for the defender. Initiative, economy, arrival order and opponents vary by start."""
import argparse

import numpy as np
import torch

from training.campaign import STEPS
from training.gpu_series import digest, run_series
from training.lines import ACTIONS, FOLDER, SCALE, load_actor
from training.lines_ppo import LineLearner, SOURCES as BASE_FILES
from training.ppo import smoke
from training.waves import BATCH, SEEDS, UPDATES, Waves
from training.waves_tensor import WaveTensor, verify

SOURCES = BASE_FILES+('training/waves.py', 'training/waves_tensor.py', 'training/waves_ppo.py',
                      'experiments/lines-v1/policy.json')


class Defender(LineLearner):
    def __init__(self, seed, batch, device):
        super().__init__(seed, batch, device)
        self.config.update(version='waves-v1', source=digest(SOURCES))
        frozen = load_actor(FOLDER/'policy.json')/SCALE
        self.frozen = torch.tensor(frozen, dtype=torch.float32, device=device)
        with torch.no_grad():
            self.prior = self.frozen*.25
            self.w.copy_(self.prior)
        self.pool = [self.prior]
        self.rush = torch.tensor([12, 10, 6, 8, 9, 5, 7, -20], device=device)

    @torch.no_grad()
    def rollout(self, it):
        rng = np.random.default_rng([self.seed, it])
        seat = (it-1) % 3
        teams = tuple(int(i != seat) for i in range(3))
        ref = Waves(self.batch, rng.integers(2**31), teams=teams, defender=seat)
        env = WaveTensor(ref, self.device)
        focus = torch.tensor(ref.focus, device=self.device, dtype=torch.long)
        own = env.seats == seat
        groups = env.games % 4
        old = self.pool[rng.integers(len(self.pool))]
        bank = torch.cat((self.w, self.frozen, old), dim=1)
        gen = torch.Generator(device=self.device).manual_seed(int(rng.integers(2**50)))
        u = torch.rand((STEPS, env.size, len(ACTIONS)), generator=gen, device=self.device)
        noise = -(-u.clamp_min(1e-7).log()).log()
        noise.masked_fill_((~own & (groups < 2))[None, :, None], 0)
        data = []
        for t in range(STEPS):
            legal = env.legal()
            x = env.features(legal)
            current, frozen, past = (x @ bank).chunk(3, dim=1)
            rush = self.rush.expand(env.size, -1).clone()
            rush[:, 1:4] -= (~env.tech[:, 1:]).long()*6
            opposition = torch.where((groups == 0)[:, None], rush.float(), frozen)
            opposition = torch.where((groups == 2)[:, None], past, opposition)
            scores = torch.where((own | (groups == 3))[:, None], current, opposition)
            orders = (scores+noise[t]).masked_fill(~legal, -1.e9).argmax(1)
            reward = env.step(orders)
            data.append((x[focus], legal[focus], orders[focus], current[focus], reward[focus].float()))
        return tuple(torch.stack(seq) for seq in zip(*data))


def main():
    run_series('ppo-waves', Defender, SEEDS, BATCH, UPDATES, verify)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    if parser.parse_args().check:
        torch.set_num_threads(1)
        verify('cpu')
        smoke('cpu', Defender)
        print('source', digest(SOURCES))
    else:
        main()

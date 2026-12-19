"""Warm-start the extended seven-unit actor on one GPU. See docs/lines-protocol.md."""
import argparse

import numpy as np
import torch
from torch import nn

from training.campaign import STEPS
from training.gpu_series import digest, run_series
from training.lines import (ACTIONS, BATCH, FEATURES, IDLE, Lines, SCALE, SEEDS,
                            UPDATES, V3_FEATURES, initial_weights)
from training.lines_tensor import LineTensor, verify
from training.ppo import Learner, smoke

SOURCES = ('training/campaign.py', 'training/campaign_tensor.py', 'training/ppo.py',
           'training/production.py', 'training/lines.py', 'training/lines_tensor.py',
           'training/lines_ppo.py', 'training/gpu_series.py', 'experiments/counters-v1/policy.json',
           'experiments/campaign-v2/inputs.json', 'experiments/campaign-v3/policy.json',
           'experiments/lines-v1/kernel.json')
LAYOUTS = ((1, 2), (1, 1, 2), (1, 2), (1, 2, 1, 2), (1, 2, 3))


class LineLearner(Learner):
    actions = ACTIONS
    features = FEATURES
    scale = SCALE

    def __init__(self, seed, batch, device):
        super().__init__(seed, batch, device)
        self.config.update(version='lines-v1', source=digest(SOURCES))
        self.prior = torch.tensor(initial_weights(), dtype=torch.float32, device=device)
        self.w = nn.Parameter(self.prior.clone())
        self.critic[0] = nn.Linear(len(FEATURES)+2, 64).to(device)
        self.opt = torch.optim.Adam([{'params': [self.w], 'lr': .012},
                                     {'params': self.critic.parameters(), 'lr': .003}])
        self.pool = [self.prior]

    @torch.no_grad()
    def rollout(self, it):
        rng = np.random.default_rng([self.seed, it])
        teams = LAYOUTS[(it-1) % len(LAYOUTS)]
        ref = Lines(self.batch, rng.integers(2**31), teams=teams)
        env = LineTensor(ref, self.device)
        focus = rng.integers(len(teams), size=self.batch)*self.batch + np.arange(self.batch)
        focus = torch.tensor(focus, device=self.device, dtype=torch.long)
        old = self.pool[rng.integers(len(self.pool))]
        opponents = torch.cat((self.w, self.prior, old), dim=1)
        group = env.games % 4
        own = torch.zeros(env.size, dtype=torch.bool, device=self.device)
        own[focus] = True
        pretrained = (group == 0) & ~own
        stochastic = own | (group > 1)
        # Random draws depend only on training seed and update. Restarting the
        # process cannot silently change the curriculum or next action samples.
        gen = torch.Generator(device=self.device).manual_seed(int(rng.integers(2**50)))
        u = torch.rand((STEPS, env.size, len(ACTIONS)), generator=gen, device=self.device)
        noise = -(-u.clamp_min(1e-7).log()).log()
        noise.masked_fill_(~stochastic[None, :, None], 0)
        data = []
        for tick in range(STEPS):
            legal = env.legal()
            x = env.features(legal)
            current, initial, past = (x @ opponents).chunk(3, dim=1)
            opponent = torch.where((group == 2)[:, None], past, initial)
            logits = torch.where((own | (group == 3))[:, None], current, opponent)
            move_logits = (logits+noise[tick]).masked_fill(~legal, -1.e9)
            # Exact old actor is the first four columns and last column of the
            # initial model when the additional base-unit features are zero.
            v3 = x[:, :len(V3_FEATURES)] @ self.prior[:len(V3_FEATURES)]
            prior_logits = v3.masked_fill(~legal, -1.e9)
            prior_logits[:, 4:IDLE] = -1.e9
            actions = torch.where(pretrained[:, None], prior_logits, move_logits).argmax(dim=1)
            payout = env.step(actions)*.25
            if tick == STEPS-1:
                payout += env.points()
            data.append((x[focus], legal[focus], actions[focus], current[focus], payout[focus].float()))
        return tuple(torch.stack(seq) for seq in zip(*data))


def main():
    run_series('ppo-lines', LineLearner, SEEDS, BATCH, UPDATES, verify)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    if parser.parse_args().check:
        torch.set_num_threads(1)
        verify('cpu')
        smoke('cpu', LineLearner)
        print('source', digest(SOURCES))
    else:
        main()

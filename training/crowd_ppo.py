"""Test whether a specialist can improve performance under varied targeting."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from training.campaign import Campaign, EXP, PERIOD, STEPS
from training.campaign_tensor import TensorCampaign
from training.crowd import SEEDS, scheduled, vary_income
from training.ppo import Learner, fingerprint, train_gpu
from training.production import from_file

PARENT = EXP/'campaign-v3/policy.json'


class CrowdGame(TensorCampaign):
    def __init__(self, env, device, plan):
        super().__init__(env, device)
        self.plan = torch.tensor(plan, dtype=torch.long, device=device)

    def enemy(self):
        row = self.plan[max(0, self.turn-1)//PERIOD]
        return torch.where(row < 0, super().enemy(), row*self.n + self.games)

    def step(self, actions):
        shaped = super().step(actions)*.1
        if self.turn == STEPS:
            ranking = self.score.reshape(self.p, self.n)
            winners = (ranking-ranking.amax(dim=0)).abs() <= 1e-9
            return shaped + (winners.double()/winners.sum(dim=0)).reshape(-1)
        return shaped


class Specialist(Learner):
    def __init__(self, seed, batch, device):
        super().__init__(seed, batch, device)
        version = hashlib.sha256(fingerprint().encode())
        for path in (PARENT, Path(__file__), Path(__file__).with_name('crowd.py')):
            version.update(path.read_bytes().replace(b'\r\n', b'\n'))
        self.config.update(version='crowd-ppo-v1', source=version.hexdigest())
        self.prior = torch.tensor(from_file(PARENT), device=device, dtype=torch.float32)
        with torch.no_grad():
            self.w.copy_(self.prior)
        self.pool = [self.prior]

    def scenario(self, it):
        rng = np.random.default_rng([self.seed, it])
        count = 5 if it % 2 else 7
        ref = Campaign(self.batch, rng.integers(2**31), teams=(None,)*count)
        vary_income(ref, rng)
        focus = rng.integers(count, size=self.batch)*self.batch + np.arange(self.batch)
        return CrowdGame(ref, self.device, scheduled(ref, rng)), focus, rng


def verify_crowd(device):
    from training.matches import team_points
    from training.train_campaign import sample
    rng = np.random.default_rng(371)
    for p in (5, 7, 8):
        game = Campaign(32, 731, teams=(None,)*p)
        plan = scheduled(game, rng)
        model = CrowdGame(game, device, plan)
        reference = game
        for t in range(STEPS):
            mask = reference.legal()
            move, _ = sample(np.zeros_like(mask, dtype=float), mask, rng)
            # Find the default target after production, before any damage.
            if (t+1) % PERIOD == 0:
                import copy
                shadow = copy.deepcopy(reference)
                shadow.step(move)
                order = plan[t//PERIOD]
                selected = np.where(order < 0, shadow.contacts, order)
            else:
                selected = None
            r = reference.step(move, selected)*.1
            if t == STEPS-1:
                r += team_points(reference).ravel()
            y = model.step(torch.tensor(move, dtype=torch.long, device=device))
            np.testing.assert_allclose(y.cpu().numpy(), r, rtol=0, atol=1e-8)
            np.testing.assert_array_equal(model.hp.cpu().numpy(), reference.hp)
            np.testing.assert_array_equal(model.last_seen.cpu().numpy(), reference.last_seen)
    print('CROWD PARITY', device, 'passed', flush=True)


def main():
    verify_crowd('cuda')
    train_gpu('ppo-crowd', learner=Specialist, seeds=SEEDS)


if __name__ == '__main__':
    main()

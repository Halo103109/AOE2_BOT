"""Use the verified seven-unit producer, masking absent armies only during combat."""
import numpy as np
import torch

from training.campaign import PERIOD, STEPS
from training.lines import IDLE, SLOT
from training.lines_tensor import LineTensor
from training.waves import WAVES, Waves


class WaveTensor(LineTensor):
    def __init__(self, world, device):
        super().__init__(world, device)
        self.present = torch.tensor(world.present, device=device, dtype=torch.bool)
        self.aim = torch.tensor(world.aim, device=device, dtype=torch.long)*world.n+self.games
        self.front = torch.zeros_like(self.score)
        self.gap = torch.zeros_like(self.score)
        self.damage = torch.zeros_like(self.score)
        self.in_clash = False

    def enemy(self):
        # Called exactly once by LineTensor.step, after production and before observation.
        if not self.in_clash:
            raise RuntimeError('no wave to resolve')
        self.in_clash = False
        self.assembled = self.hp
        self.hp = self.assembled*self.active[:, None]
        return self.aim[self.index_wave]

    def step(self, actions):
        if (self.turn+1) % PERIOD:
            return super().step(actions)
        self.index_wave = self.turn//PERIOD
        self.active = self.present[self.index_wave]
        self.in_clash = True
        seen, last, score = self.last_seen, self.contacts, self.score.clone()
        super().step(actions)
        if self.in_clash:
            raise RuntimeError('combat hook was skipped')
        live = self.active
        self.contacts = torch.where(live, self.contacts, last)
        self.last_seen = torch.where(live[:, None], self.last_seen, seen)
        self.score = torch.where(live, self.score, score)
        self.efficiency = torch.where(live, self.efficiency, torch.ones_like(self.efficiency))
        self.front = (self.hp*self.value).sum(1)
        self.gap = self.margin(self.front)
        self.hp = torch.where(live[:, None], self.hp, self.assembled)
        self.damage += ((self.assembled-self.hp)*self.value).sum(1)
        self.assembled = None
        return (.8*(self.gap/900).tanh()+.2*(self.front > 0))*live


def verify(device, n=48):
    rng = np.random.default_rng(15629)
    checks = away = upgrades = 0
    for mode in (*WAVES, 'train'):
        for size, defender in ((2, 0), (3, 1), (3, 2), (5, 0), (8, 4)):
            teams = tuple(int(i != defender) for i in range(size))
            world = Waves(n, rng.integers(2**31), teams=teams, defender=defender, mode=mode)
            other = WaveTensor(world, device)
            for t in range(STEPS):
                def same(x, y, name):
                    np.testing.assert_allclose(x, y.cpu().numpy(), atol=1e-7, rtol=0,
                                               err_msg=f'{name} mode={mode} seats={size} step={t}')
                legal = world.legal()
                allowed = other.legal()
                same(legal, allowed, 'legal')
                same(world.features(legal), other.features(allowed), 'features')
                moves = np.where(legal, rng.random(legal.shape), -1).argmax(1)
                same(world.step(moves), other.step(torch.tensor(moves, device=device)), 'payout')
                for key in ('stock', 'tech', 'hp', 'score', 'contacts', 'losses', 'efficiency',
                            'investment', 'trained', 'researches', 'last_seen', 'converted', 'front',
                            'damage', 'gap'):
                    same(getattr(world, key), getattr(other, key), key)
                expected = np.where(np.abs(world.job[:, SLOT]) == np.arange(1, IDLE+1),
                                    world.eta[:, SLOT], 0)
                same(expected, other.eta, 'eta')
                checks += world.size
            away += int((~world.present).sum())
            upgrades += int(world.converted.sum())
    if not away or not upgrades:
        raise RuntimeError('inadequate verification')
    print('WAVE PARITY', device, checks, 'seat-steps,', away, 'absences,', upgrades, 'upgrades', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    verify('cpu')

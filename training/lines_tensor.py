"""CUDA rollouts of the seven-unit model. Verify against training.lines before fitting."""
import numpy as np
import torch

from training.campaign import PERIOD, STEP, STEPS
from training.campaign_tensor import TensorCampaign
from training.lines import (COST, DISABLED, HP, IDLE, INDEX, Lines, RESEARCH, SHOTS,
                            SLOT, THRESHOLDS, TIME, UPGRADE, VALUE)


class LineTensor(TensorCampaign):
    def __init__(self, ref, device):
        super().__init__(ref, device)

        def to(x, dtype=torch.float64):
            return torch.tensor(x, device=device, dtype=dtype)

        self.opens = to(ref.opens, torch.long)
        self.enabled = to(ref.enabled, torch.bool)
        self.converted = to(ref.converted)
        self.slots = to(SLOT, torch.long)
        self.shared = to(SLOT[:, None] == SLOT[None, :], torch.float32)
        self.eta = to(np.where(np.abs(ref.job[:, SLOT]) == np.arange(1, IDLE+1),
                               ref.eta[:, SLOT], 0), torch.long)
        self.eye = torch.eye(IDLE+1, device=device)
        self.index, self.thresholds = to(INDEX, torch.long), to(THRESHOLDS)
        self.hp_per, self.value = to(HP), to(VALUE)
        self.times, self.research = to(TIME, torch.long), to(RESEARCH, torch.long)
        self.cost, self.upgrade = to(COST), to(UPGRADE)
        self.shots = [to(s.tolist()) for s in SHOTS]
        self.base = torch.ones((self.size, 3), dtype=torch.bool, device=device)

    def legal(self):
        idle = (self.eta.gt(0).float() @ self.shared) == 0
        idle &= self.opens[:, self.slots] <= self.turn
        enabled = torch.cat((self.enabled, ~self.tech[:, 1:]), dim=1)
        ready = torch.cat((self.tech, self.base), dim=1)
        prices = torch.where(ready[:, :, None], self.cost, self.upgrade)
        valid = idle & enabled & (self.stock[:, None, :] >= prices).all(dim=2)
        return torch.cat((valid, self.one), dim=1)

    def features(self, legal):
        counts = (self.hp/self.hp_per).ceil()
        parts = [self.stock.floor(), counts[:, :4], self.last_seen[:, :4],
                 self.tech[:, 1:].double(), counts[:, 4:], self.last_seen[:, 4:],
                 (self.opens <= self.turn).double(),
                 ((self.opens > self.turn) & (self.opens < DISABLED)).double(),
                 legal[:, :IDLE].double()]
        raw = torch.cat(parts, dim=1)
        return torch.cat((self.one, raw[:, self.index] >= self.thresholds), dim=1).float()

    def step(self, actions):
        orders = self.eye[actions, :IDLE].bool()
        ready = torch.cat((self.tech, self.base), dim=1)
        upgrading = orders & ~ready
        bill = upgrading.double() @ self.upgrade
        self.investment += bill
        self.researches += upgrading.sum(1)
        self.stock -= bill+(orders & ready).double() @ self.cost
        self.stock += self.flow[:, self.turn]*self.efficiency[:, None]
        self.turn += 1
        self.eta += torch.where(ready, self.times, self.research)*orders
        complete = (self.eta > 0) & (self.eta <= STEP)
        self.eta = (self.eta-STEP).clamp_min(0)
        recruits = complete & ready
        self.hp += recruits*self.hp_per
        self.trained += recruits
        changed = complete[:, 1:4] & ~self.tech[:, 1:]
        self.tech |= complete[:, :4]
        old_hp = self.hp[:, 4:]*changed
        count = (old_hp/self.hp_per[4:]).ceil()
        self.converted += count
        self.hp[:, 1:4] += old_hp+count*(self.hp_per[1:4]-self.hp_per[4:])
        self.hp[:, 4:] -= old_hp
        if self.turn % PERIOD:
            return torch.zeros_like(self.score)
        target = self.enemy()
        before = (self.hp/self.hp_per).ceil()
        self.last_seen = before[target]
        self.contacts = target // self.n
        if self.p != 2:
            hit = self.contacts.reshape(self.p, 1, self.n) == self.seat_ids
        for damage in self.shots:
            group = (self.hp*self.value).argmax(1)
            outgoing = ((self.hp/self.hp_per).ceil()*damage[group[target]]).sum(1)
            incoming = (outgoing[target] if self.p == 2 else
                        (outgoing.view(self.p, 1, self.n)*hit).sum(0).reshape(-1))
            self.hp -= incoming[:, None]*self.eye[group, :IDLE]
            self.hp.clamp_min_(0)
        self.losses += before-(self.hp/self.hp_per).ceil()
        reward = (self.margin((self.hp*self.value).sum(1))/300).tanh()
        self.efficiency = 1+.15*reward.clamp_max(0)
        self.score += reward
        return reward

    def points(self):
        side = (self.same_team @ self.score.reshape(self.p, self.n))/self.same_team.sum(1)[:, None]
        top = (side-side.amax(dim=0)).abs() <= 1e-9
        return (self.same_team.T @ (top.double()/top.sum(dim=0))).reshape(-1)


def verify(device, n=48):
    rng = np.random.default_rng(15004)
    checks = conversions = 0
    for layout in ((1, 2), (1, 2, 2), (2, 1, 1, 2), (1, 2, 3), (None,)*5, (None,)*8):
        ref = Lines(n, rng.integers(2**31), teams=layout)
        gpu = LineTensor(ref, device)
        for t in range(STEPS):
            def same(x, y, name):
                np.testing.assert_allclose(x, y.cpu().numpy(), atol=1e-8, rtol=0,
                                           err_msg=f'{layout} at {t}: {name}')
            legal = ref.legal()
            allowed = gpu.legal()
            same(legal, allowed, 'legal')
            same(ref.features(legal), gpu.features(allowed), 'features')
            same(ref.enemy, gpu.enemy(), 'target')
            actions = np.where(legal, rng.random(legal.shape), -1).argmax(axis=1)
            same(ref.step(actions), gpu.step(torch.tensor(actions, device=device)), 'reward')
            for key in ('stock', 'tech', 'hp', 'score', 'contacts', 'losses', 'efficiency',
                        'investment', 'trained', 'researches', 'last_seen', 'converted'):
                same(getattr(ref, key), getattr(gpu, key), key)
            expected = np.where(np.abs(ref.job[:, SLOT]) == np.arange(1, IDLE+1), ref.eta[:, SLOT], 0)
            same(expected, gpu.eta, 'lanes')
            checks += ref.size
        side = np.stack([ref.score.reshape(ref.players, n)[s[0]] for s in ref.sides])
        winners = np.abs(side-side.max(axis=0)) <= 1e-9
        result = np.zeros((ref.players, n))
        for j, seats in enumerate(ref.sides):
            result[seats] = winners[j]/winners.sum(axis=0)
        same(result.ravel(), gpu.points(), 'ranking')
        conversions += int(ref.converted.sum())
    if not conversions:
        raise RuntimeError('missing base-unit upgrade coverage')
    print('LINES PARITY', device, checks, 'seat-steps,', conversions, 'converted', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    verify('cpu')

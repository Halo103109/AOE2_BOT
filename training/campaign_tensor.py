"""Fixed-shape tensor implementation of Campaign, checked against its CPU reference."""
import numpy as np
import torch

from training.campaign import (COST, COUNTER, HP, PERIOD, RESEARCH, SHOTS, SLOT, STEP,
                               TIME, UPGRADE, VALUE, WAIT)
from training.production import INDEX, THRESHOLDS


class TensorCampaign:
    def __init__(self, env, device):
        self.device = device
        self.n, self.p = env.n, env.players
        self.size = env.size
        self.turn = env.turn

        def to(x, dtype=torch.float64):
            return torch.tensor(x, device=device, dtype=dtype)

        self.stock = to(env.stock)
        self.flow = to(env.flow)
        self.tech = to(env.tech, torch.bool)
        self.hp = to(env.hp)
        self.last_seen = to(env.last_seen)
        self.score = to(env.score)
        self.efficiency = to(env.efficiency)
        self.losses = to(env.losses)
        self.trained = to(env.trained)
        self.researches = to(env.researches)
        self.investment = to(env.investment)
        # Split queue slots into per-unit lanes and share one building mask.
        self.shared = to(SLOT[:, None] == SLOT[None, :], torch.float32)
        self.eta = to(np.where(np.abs(env.job[:, SLOT]) == np.arange(1, WAIT+1),
                               env.eta[:, SLOT], 0), torch.long)
        self.same_team = to([[i in group for i in range(self.p)]
                             for group in env.sides], torch.float64)
        self.hostile = (self.same_team.T @ self.same_team == 0)
        self.priority = to(env.priority, torch.long) if self.p > 2 else None
        self.rows = torch.arange(self.size, device=device)
        self.games = self.rows % self.n
        self.seats = self.rows // self.n
        self.seat_ids = torch.arange(self.p, device=device)[None, :, None]
        self.rivals = (self.rows + self.n) % self.size
        self.index = to(INDEX, torch.long)
        self.thresholds = to(THRESHOLDS)
        self.hp_per, self.value = to(HP), to(VALUE)
        self.cost, self.upgrade = to(COST), to(UPGRADE)
        self.times, self.research = to(TIME, torch.long), to(RESEARCH, torch.long)
        self.shots = [to(s.tolist()) for s in SHOTS]
        self.one = torch.ones((self.size, 1), dtype=torch.bool, device=device)
        self.eye = torch.eye(WAIT+1, device=device)
        self.counter = to(COUNTER, torch.long)
        self.contacts = to(env.contacts, torch.long)

    def legal(self):
        available = (self.eta.gt(0).float() @ self.shared) == 0
        prices = torch.where(self.tech[:, :, None], self.cost, self.upgrade)
        can = available & (self.stock[:, None, :] >= prices).all(dim=2)
        return torch.cat((can, self.one), dim=1)

    def features(self):
        raw = torch.cat((self.stock.floor(), (self.hp/self.hp_per).ceil(),
                         self.last_seen, self.tech[:, 1:].double()), dim=1)
        flags = raw[:, self.index] >= self.thresholds
        return torch.cat((self.one, flags), dim=1).float()

    def baseline(self):
        seen = self.last_seen * self.hp_per * self.value
        signal = self.counter[seen.argmax(dim=1)]
        prior = self.eye[signal]*3*(seen.amax(dim=1, keepdim=True) > 0)
        prior[:, :WAIT] += self.tech.float()*.8
        prior[:, WAIT] = -1
        return prior

    def enemy(self):
        if self.p == 2:
            return self.rivals
        power = (self.hp*self.value).sum(1).reshape(self.p, self.n)
        choices = power[None, :, :].masked_fill(~self.hostile[:, :, None], -float('inf'))
        tied = choices == choices.amax(dim=1, keepdim=True)
        seats = self.priority.masked_fill(~tied, self.p).argmin(dim=1)
        return seats.reshape(-1)*self.n + self.games

    def margin(self, power):
        if self.p == 2:
            return power - power[self.rivals]
        by_side = self.same_team @ power.reshape(self.p, self.n)
        by_seat = self.same_team.T @ by_side
        other = by_seat[None, :, :].masked_fill(~self.hostile[:, :, None], -float('inf'))
        return (by_seat-other.amax(dim=1)).reshape(-1)

    def step(self, actions):
        # Callers mask illegal orders before this fast path, avoiding CPU synchronization.
        orders = self.eye[actions, :WAIT].bool()
        producing = orders & self.tech
        studying = orders & ~self.tech
        bill = studying.double() @ self.upgrade
        self.stock -= bill + producing.double() @ self.cost
        self.investment += bill
        self.researches += studying.sum(1)
        self.stock += self.flow[:, self.turn] * self.efficiency[:, None]
        self.turn += 1
        self.eta += torch.where(self.tech, self.times, self.research)*orders
        complete = (self.eta > 0) & (self.eta <= STEP)
        self.eta = (self.eta-STEP).clamp_min(0)
        recruits = complete & self.tech
        self.tech |= complete
        self.hp += recruits * self.hp_per
        self.trained += recruits
        if self.turn % PERIOD:
            return torch.zeros_like(self.score)
        targets = self.enemy()
        before = (self.hp/self.hp_per).ceil()
        self.last_seen = before[targets]
        self.contacts = targets // self.n
        if self.p != 2:
            incidence = (self.contacts.reshape(self.p, 1, self.n) == self.seat_ids)
        for damage in self.shots:
            group = (self.hp*self.value).argmax(1)
            outgoing = ((self.hp/self.hp_per).ceil() * damage[group[targets]]).sum(1)
            if self.p == 2:
                incoming = outgoing[targets]
            else:
                incoming = (outgoing.view(self.p, 1, self.n) * incidence).sum(0).reshape(-1)
            self.hp -= incoming[:, None]*self.eye[group, :WAIT]
            self.hp.clamp_min_(0)
        self.losses += before - (self.hp/self.hp_per).ceil()
        reward = (self.margin((self.hp*self.value).sum(1))/300).tanh()
        self.score += reward
        self.efficiency = 1 + .15*reward.clamp_max(0)
        return reward

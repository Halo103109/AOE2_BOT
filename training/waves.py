"""A single defender meets one or more attacking armies. Nonparticipants keep producing."""
import numpy as np

from training.campaign import PERIOD, STEPS, TRAIN
from training.lines import HP, IDLE, Lines, VALUE, combat

WAVES = ('together', 'relay', 'late', 'mixed')
CONTACTS = STEPS//PERIOD
SEEDS = (9101, 9201, 9301, 9401, 9501)
BATCH, UPDATES = 2048, 320


def arrivals(rng, players, defender, n, mode):
    """Rotate the first army independently of slot order. No exposed next-contact feature."""
    if not 0 <= defender < players or n < 1 or players < 2:
        raise ValueError('unknown defender or no attack')
    army = np.delete(np.arange(players), defender)
    rank = rng.random((players-1, n)).argsort(axis=0)
    pattern = rng.integers(len(WAVES), size=n) if mode=='train' else np.full(n, WAVES.index(mode))
    at = rng.integers(2, CONTACTS, n)
    present = np.ones((CONTACTS, players, n), dtype=bool)
    target = np.empty((CONTACTS, players, n), dtype=int)
    for i in range(CONTACTS):
        active = rank == (i % (players-1))
        active |= (pattern == 0) | ((pattern == 2) & (i >= at))
        early = (pattern == 2) & (i < at)
        active[:, early] = rank[:, early] == 0
        active |= (pattern == 3) & (rng.random(rank.shape) < .42)
        present[i, army] = active
        # A fixed first-arriving group, or the next present group in circular order.
        target[i, army] = defender
        target[i, defender] = army[np.where(active, rank, players).argmin(axis=0)]
    return present.reshape(CONTACTS, -1), target.reshape(CONTACTS, -1)


def guard_reward(margin, alive):
    return .8*np.tanh(margin/900)+.2*alive


class Waves(Lines):
    def __init__(self, n, seed, *, teams, defender, mode='train', group='train', traces=TRAIN, source=None):
        if not 0 <= defender < len(teams):
            raise ValueError('unknown defender')
        base, extra = np.random.SeedSequence(seed).generate_state(2)
        super().__init__(n, base, teams=teams, group=group, traces=traces, source=source)
        if len(self.sides) != 2 or [defender] not in self.sides:
            raise ValueError('one defender and one attacking side required')
        self.defender = defender
        self.focus = defender*n+np.arange(n)
        self.present, self.aim = arrivals(np.random.default_rng(extra), self.players, defender, n, mode)
        self.front = np.zeros(self.size)
        self.gap = np.zeros(self.size)
        self.damage = np.zeros(self.size)

    def step(self, actions):
        actions = np.asarray(actions)
        if (self.turn >= STEPS or actions.shape != (self.size,) or actions.dtype.kind not in 'iu'
                or (actions < 0).any() or (actions > IDLE).any()
                or not self.legal()[np.arange(self.size), actions].all()):
            raise ValueError('invalid order')
        self._accept(actions)
        self.stock += self.flow[:, self.turn]*self.efficiency[:, None]
        self.turn += 1
        self._advance()
        if self.turn % PERIOD:
            return np.zeros(self.size)
        idx = self.turn//PERIOD-1
        engaged = self.present[idx]
        targets = self.target_rows(self.aim[idx])
        if not np.all(engaged[targets]):
            raise ValueError('target absent from this wave')
        local = np.where(engaged[:, None], self.hp, 0)
        before = np.ceil(local/HP)
        self.last_seen[engaged] = before[targets[engaged]]
        self.contacts[engaged] = targets[engaged]//self.n
        combat(local, targets)
        self.losses += before-np.ceil(local/HP)
        self.damage += (np.where(engaged[:, None], self.hp-local, 0)*VALUE).sum(1)
        self.hp[engaged] = local[engaged]
        self.front = (local*VALUE).sum(1)
        self.gap = self._margin(self.front)
        result = np.tanh(self.gap/300)*engaged
        self.score += result
        self.efficiency = 1+.15*np.minimum(result, 0)
        return guard_reward(self.gap, self.front > 0)*engaged

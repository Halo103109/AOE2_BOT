"""Integer harvest, delivery and marching queues on the shared one-second clock."""
import numpy as np

from training.lines import (COST, FOLDER, HP, IDLE, INDEX, Lines, SLOT, THRESHOLDS,
                            load_actor)

# Hundredths of a resource per active villager-second, before delivery.
RATES = np.array([32, 36, 37])
POLICY = load_actor(FOLDER/'policy.json')


class Gathering:
    """A resource trip carries fractional output forward. Only full units can be spent."""
    def __init__(self, workers, interval, threatened):
        self.n = n = len(workers)
        self.initial = workers.copy()
        self.active = workers.copy()
        self.interval = interval.copy()
        self.threatened = threatened.copy()
        self.haul = np.zeros_like(workers)
        self.collected = np.zeros_like(workers)
        self.delivered = np.zeros_like(workers)
        self.idle = np.zeros(n, dtype=int)
        self.moving = np.zeros_like(workers)
        self.walk_end = np.full(n, -1)
        self.walked = np.zeros(n, dtype=int)
        self.training_end = np.full(n, -1)
        self.worker_spend = np.zeros(n, dtype=int)
        self.births = np.zeros(n, dtype=int)
        self.closed_until = np.zeros(n, dtype=int)
        self.rows = np.arange(n)

    def arrive(self, t):
        joined = self.training_end == t
        self.births += joined
        self.active[joined, 0] += 1
        self.training_end[joined] = -1
        returned = self.walk_end == t
        self.active[returned] += self.moving[returned]
        self.moving[returned] = 0
        self.walk_end[returned] = -1

    def allocate(self, t, stock, invest=True, shift=True):
        """Train villagers or move up to two. Work already in transit cannot be retasked."""
        if invest:
            build = (self.training_end < 0) & (stock[:, 0] >= 160)
            build &= (self.active+self.moving).sum(axis=1) < 45
            self.training_end[build] = t+25
            stock[build, 0] -= 50
            self.worker_spend[build] += 50
        if shift:
            urgency = stock/np.array([110, 95, 75])
            blocked = self.closed_until > t
            urgency[self.rows[blocked], self.threatened[blocked]] = np.inf
            target = urgency.argmin(axis=1)
            # Move from a large work group, or preferentially from the point under attack.
            donors = self.active.copy()
            donors[self.rows[blocked], self.threatened[blocked]] += 20
            donors[self.rows, target] = -1
            source = donors.argmax(axis=1)
            enough = self.active[self.rows, source] >= 5
            change = ((urgency.min(axis=1) < 1) | blocked) & enough & (self.walk_end < 0)
            rows = self.rows[change]
            self.active[rows, source[change]] -= 2
            self.moving[rows, target[change]] += 2
            self.walk_end[rows] = t+4

    def work(self, t, suppressed):
        """Advance [t, t+1); a five-second recovery follows the last threatened second."""
        self.closed_until[suppressed] = t+6
        closed = np.flatnonzero(self.closed_until > t)
        active = self.active.copy()
        self.idle[closed] += active[closed, self.threatened[closed]]
        self.walked += self.moving.sum(axis=1)
        active[closed, self.threatened[closed]] = 0
        load = active*RATES
        self.haul += load
        self.collected += load

    def deliver(self, t, stock):
        rows = np.flatnonzero((t % self.interval) == 0)
        unload = self.haul[rows]//100
        self.haul[rows] -= unload*100
        self.delivered[rows] += unload
        stock[rows] += unload

    def audit(self):
        np.testing.assert_array_equal(self.delivered*100+self.haul, self.collected)
        np.testing.assert_array_equal((self.active+self.moving).sum(axis=1),
                                      self.initial.sum(axis=1)+self.births)
        if np.any(self.active < 0) or np.any(self.moving < 0):
            raise AssertionError('negative workforce')


class Depot(Lines):
    """Lanes reuse Lines. A completed order must still reach its resource point."""
    def __init__(self, stock, travel):
        self.size = n = len(stock)
        self.turn = 0
        self.stock = stock.copy()
        self.initial = stock.copy()
        self.travel = travel.copy()
        self.opens = np.zeros((n, 3), dtype=int)
        self.enabled = np.ones((n, 4), dtype=bool)
        self.tech = np.zeros((n, 4), dtype=bool)
        self.tech[:, 0] = True
        self.eta = np.zeros((n, 3), dtype=int)
        self.job = np.zeros_like(self.eta)
        self.investment = np.zeros_like(self.stock)
        self.order_cost = np.zeros_like(self.stock)
        self.researches = np.zeros(n, dtype=int)
        self.hp = np.zeros((n, IDLE))
        self.last_seen = np.zeros_like(self.hp)
        self.trained = np.zeros((n, IDLE), dtype=int)
        self.enroute = np.full_like(self.trained, -1)
        self.idle = np.zeros(n, dtype=int)
        self.stable_gold_short = np.zeros(n, dtype=int)

    def produce(self, action):
        if not self.legal()[np.arange(self.size), action].all():
            raise ValueError('illegal order')
        old = self.stock.copy()
        self._accept(action)
        self.order_cost += old-self.stock

    def decision(self, extra_knights, extra_spears):
        mask = self.legal()
        raw = self.observed(mask)
        raw[:, 3:7] += (self.enroute[:, :4] >= 0)
        raw[:, 14:17] += (self.enroute[:, 4:] >= 0)
        raw[:, 3] += extra_knights.astype(int)
        raw[:, 14] += extra_spears
        x = np.column_stack((np.ones(self.size, dtype=bool), raw[:, INDEX] >= THRESHOLDS))
        return np.where(mask, x @ POLICY, -(2**30)).argmax(axis=1)

    def tick(self):
        self.idle += (self.eta == 0).sum(axis=1)
        self.stable_gold_short += ((self.stock[:, 2] < 75) & (self.stock[:, 0] >= 60)
                                   & (self.eta[:, SLOT[0]] == 0))
        self.eta = np.maximum(self.eta-1, 0)

    def arrive(self, t):
        """Complete research before combat. A production trip is shorter than any train time."""
        self.turn = t
        rows, lanes = np.where((self.job != 0) & (self.eta == 0))
        jobs = self.job[rows, lanes]
        self.job[rows, lanes] = 0
        births, unit = rows[jobs > 0], jobs[jobs > 0]-1
        if len(births):
            if np.any(self.enroute[births, unit] >= 0):
                raise RuntimeError('overlapping recruitment trips')
            self.trained[births, unit] += 1
            self.enroute[births, unit] = t+self.travel[births]
        done, line = rows[jobs < 0], -jobs[jobs < 0]-1
        if len(done):
            self.tech[done, line] = True
            base = line+3
            count = np.ceil(self.hp[done, base]/HP[base])
            self.hp[done, line] += self.hp[done, base]+count*(HP[line]-HP[base])
            self.hp[done, base] = 0
        at, unit = np.where(self.enroute == t)
        if len(at):
            self.enroute[at, unit] = -1
            self.place(at, unit, 1)

    def place(self, rows, unit, count):
        """Handle research that finished while a reserve was marching."""
        superior = np.maximum(unit-3, 0)
        actual = np.where((unit >= 4) & self.tech[rows, superior], superior, unit)
        self.hp[rows, actual] += count*HP[actual]

    def audit(self, gatherers):
        paid = self.order_cost.copy()
        paid[:, 0] += gatherers.worker_spend
        np.testing.assert_array_equal(self.stock+paid, self.initial+gatherers.delivered)
        if np.any(self.stock < 0) or np.any(self.eta < 0):
            raise AssertionError('negative inventory')
        pending = np.maximum(self.job-1, 0)
        charged = ((COST[pending]*(self.job > 0)[:, :, None]).sum(axis=1)
                   + self.trained @ COST+self.investment)
        np.testing.assert_array_equal(charged, self.order_cost)

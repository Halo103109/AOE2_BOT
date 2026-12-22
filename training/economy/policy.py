"""Labor only. Policies see a single seat's public observation every 90 s or at a phase change."""
from __future__ import annotations

from math import exp, tanh
from random import Random

from tools import net_opening, net_ramp

# Each phase starts with the existing Shift baseline. Entries are F/W/G/S percentages.
DARK = ((72, 28, 0, 0), (81, 19, 0, 0), (63, 37, 0, 0), (68, 32, 0, 0), (76, 24, 0, 0))
FEUDAL = ((26, 49, 25, 0), (38, 38, 24, 0), (30, 49, 21, 0),
          (29, 37, 34, 0), (48, 33, 19, 0))
PROMOTION = (net_ramp.ADVANCING, (30, 48, 22, 0), (14, 68, 18, 0),
             (14, 48, 38, 0), (45, 35, 20, 0))
MENU = (DARK, DARK, PROMOTION, FEUDAL, FEUDAL)
FEATURES = ('start', 'dark', 'advancing', 'feudal', 'late', 'villagers', 'food',
            'wood', 'gold', 'room', 'queue', 'ranges', 'time')
PERIOD = 90


def state(view):
    n = sum(u.kind == 'villager' for u in view.own)
    towns = [u for u in view.own if u.kind == 'town_center' and u.finished]
    advancing = any('feudal' in u.queue for u in towns)
    phase = (2 if advancing else int(n >= 12)) if view.age == 1 else 3 + int(n >= 30)
    x = [int(i == phase) for i in range(len(MENU))]
    x.extend([n/40, *(min(a/600, 1) for a in view.stock[:3]),
              min(max(view.limit - view.pop, 0), 10)/10,
              int(any(u.queue for u in towns)),
              min(sum(u.kind == 'range' and u.finished for u in view.own)/2, 1),
              min(1, view.tick / (view.hz * 1200))])
    return phase, x


def forward(model, x):
    def layer(inputs, weights, bias):
        return [b + sum(v*w for v, w in zip(inputs, row, strict=True))
                for b, row in zip(bias, weights, strict=True)]
    hidden = [tanh(a) for a in layer(x, model['w1'], model['b1'])]
    logits = layer(hidden, model['w2'], model['b2'])
    peak = max(logits)
    mass = [exp(a-peak) for a in logits]
    return [a/sum(mass) for a in mass]


class Labor:
    """Never modify the shared plan or interrupt a worker returning cargo."""
    def __init__(self, governor, arm, model=None, sample=None):
        self.gov = governor
        self.opening = net_opening.Opening(governor, 'pressure')
        self.arm = arm
        self.model = model
        self.random = None if sample is None else Random(sample)
        self.log = []
        self.phase = self.last = None

    def choose(self, phase, x):
        if self.arm in ('A', 'B'):
            return 0
        if self.arm in ('food', 'wood'):
            return (1 if self.arm == 'food' else 2) if phase < 2 else 0
        if self.model is None:
            raise ValueError('missing policy')
        probabilities = forward(self.model, x)
        if self.random is not None:
            return self.random.choices(range(len(probabilities)), weights=probabilities)[0]
        return max(range(len(probabilities)), key=probabilities.__getitem__)

    def __call__(self, view):
        if view.age > 2:
            return self.opening(view)
        phase, x = state(view)
        if self.phase != phase or view.tick >= self.last + PERIOD * view.hz:
            action = self.choose(phase, x)
            self.phase, self.last = phase, view.tick
            self.target = DARK[0] if self.arm == 'A' and phase == 2 else MENU[phase][action]
            self.log.append(dict(t=view.tick/view.hz, phase=phase, x=x, action=action,
                                 shares=list(self.target)))
        book = self.gov.book
        schedule = list(book['labor'])
        schedule[view.age - 1] = list(self.target)
        try:
            self.gov.book = dict(book, labor=schedule)
            return self.opening(view)
        finally:
            self.gov.book = book

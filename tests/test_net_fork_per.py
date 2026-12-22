"""Run every generated action in a strict offline interpreter, without a game."""
from collections import defaultdict
from fractions import Fraction
import math
import random
import re
import unittest

from tools import net_emit, net_fork, net_fork_per as per, net_fork_xs as xs

GOAL = re.compile(r'\(up-modify-goal (\d+) ([cg]):(=|\+|-|\*|/|min|max) (-?\d+)\)')
TEST = re.compile(r'\(up-compare-goal (\d+) ([cg]):(==|>) (-?\d+)\)')
BASE = [4, 1, 3, 1, 2, 0, 340, 26, 45, 6, 1, 937]
ROUNDING = {
    'half-even': round,
    'half-up': lambda v: math.floor(v + Fraction(1, 2)),
    'half-away': lambda v: int(math.copysign(math.floor(abs(v) + Fraction(1, 2)), v)),
}


def parse(text):
    head, body = text.split('(defrule\n')
    facts, actions = body.removesuffix(')\n').split('=>')
    assert head == ''
    return [[line.strip() for line in part.strip().splitlines()] for part in (facts, actions)]


RULES = [parse(text) for text in per.rules()]


def network(bow=0, skirmisher=0, weights=()):
    """Scores 2 and 3 are the given biases plus weights on the binned inputs."""
    w1 = [[int(i == j) for j in range(12)] for i in range(16)]
    w2 = [[0]*16 for _ in range(4)]
    for row, i, w in weights:
        w2[row][i] = w
    return dict(w1=w1, b1=[0]*16, w2=w2, b2=[0, 0, bow, skirmisher])


def run(raw, model=None, *, goals=None, reply=True, nearest=round):
    """Return all goals and what abFork saw at each call."""
    g = defaultdict(lambda: -1) if goals is None else goals
    g.update(zip(per.RAW, raw, strict=True))
    calls = []

    def true(expr):
        if expr == '(true)':
            return True
        a, kind, op, b = TEST.fullmatch(expr).groups()
        a, b = g[int(a)], g[int(b)] if kind == 'g' else int(b)
        return a == b if op == '==' else a > b

    for facts, actions in RULES:
        if not all([true(expr) for expr in facts]):
            continue
        for action in actions:
            if action == per.CALL:
                calls.append(([g[k] for k in xs.INPUTS], g[xs.ACK]))
                if reply and g[xs.ACK] == 1:
                    y = net_emit.score(model or network(), calls[-1][0])
                    g.update(zip(xs.SCORES, y, strict=True))
                    g[xs.ACK] = 2
                continue
            dest, kind, op, arg = GOAL.fullmatch(action).groups()
            d, v = int(dest), g[int(arg)] if kind == 'g' else int(arg)
            g[d] = {'=': lambda: v, '+': lambda: g[d]+v, '-': lambda: g[d]-v, '*': lambda: g[d]*v,
                    '/': lambda: nearest(Fraction(g[d], v)),
                    'min': lambda: min(g[d], v), 'max': lambda: max(g[d], v)}[op]()
            assert -2**31 <= g[d] < 2**31, action
    return g, calls


class ForkBridge(unittest.TestCase):
    def check_bins(self, raw, nearest=round):
        g, calls = run(raw, nearest=nearest)
        self.assertEqual(calls, [(net_fork.encode(raw), 1)], raw)
        self.assertEqual([g[k] for k in per.RAW], raw)

    def test_every_bin_edge_and_rounding_mode(self):
        for name, nearest in ROUNDING.items():
            for i, d in enumerate(net_fork.DIV):
                start = 600 if i == 11 else 0
                edges = {start+k*d+e for k in range(18) for e in (-1, 0, d//2, d-1)}
                for v in sorted(edges | {0, 599, 600, 10**6, 2**31-1}):
                    if v >= 0:
                        with self.subTest(rounding=name, field=i, value=v):
                            self.check_bins([*BASE[:i], v, *BASE[i+1:]], nearest)

    def test_mixed_and_extreme_snapshots(self):
        rng = random.Random(39)
        for _ in range(500):
            raw = [rng.randrange(20*d) for d in net_fork.DIV]
            raw[9], raw[11] = rng.randrange(-20, 20), rng.randrange(2400)
            self.check_bins(raw)
        for room in (-2**31, -200, -1, 0):
            self.check_bins([*BASE[:9], room, *BASE[10:]])
        self.check_bins([2**31-1]*12)

    def test_only_a_strictly_better_skirmisher_is_advised(self):
        for bow, skirm in ((5, 5), (0, 0), (-7, -7), (6, 5), (5, 6), (-6, -5), (-5, -6), (0, -1)):
            with self.subTest(bow=bow, skirmisher=skirm):
                g, _ = run(BASE, network(bow, skirm))
                self.assertEqual((g[per.VALID], g[per.ADVICE]), (1, int(skirm > bow)))
        # Enemy archers favour skirmishers, enemy skirmishers favour archers.
        model = network(weights=((3, 2, 9), (2, 3, 9)))
        for foes, advice in (((5, 1), 1), ((3, 3), 0), ((1, 5), 0), ((90, 15), 0)):
            g, _ = run([*BASE[:2], *foes, *BASE[4:]], model)
            self.assertEqual(g[per.ADVICE], advice, foes)

    def test_stale_receipt_and_failed_call(self):
        better = network(skirmisher=9)
        for old_ack in (-1, 0, 1, 2):
            old = defaultdict(lambda: -1, {xs.ACK: old_ack, per.VALID: 1, per.ADVICE: 1,
                                           **dict(zip(xs.SCORES, (1, 2, 3, 99)))})
            g, calls = run(BASE, goals=old, reply=False)
            self.assertEqual((len(calls), g[xs.ACK], g[per.VALID], g[per.ADVICE]), (1, 1, 0, 0))
            self.assertEqual([g[k] for k in xs.SCORES], [0]*4)
        # The same goals over success, failure, recovery and a changed preference.
        g = defaultdict(lambda: -1)
        for model, reply, want in ((better, True, (1, 1)), (better, False, (0, 0)),
                                   (better, True, (1, 1)), (network(bow=9), True, (1, 0))):
            run(BASE, model, goals=g, reply=reply)
            self.assertEqual((g[per.VALID], g[per.ADVICE]), want)

    def test_fragment_is_pure_and_small(self):
        self.assertEqual(per.rules(), per.rules())
        self.assertFalse(set(per.RAW) & {*xs.INPUTS, *xs.SCORES, xs.ACK, per.VALID, per.ADVICE})
        actions = [a for _, ops in RULES for a in ops]
        self.assertTrue(all(1 <= len(ops) <= 16 for _, ops in RULES))
        self.assertEqual(actions.count(per.CALL), 1)
        written = {int(GOAL.fullmatch(a)[1]) for a in actions if a != per.CALL}
        self.assertEqual(written, {*xs.INPUTS, *xs.SCORES, xs.ACK, per.VALID, per.ADVICE})


if __name__ == '__main__':
    unittest.main()

"""Branch isolation, sensor mapping, output parity and fallbacks for AB-NetD."""
from collections import defaultdict
import random
import unittest

from tests.test_net_link import execute, parse, MODEL, records
from tests.test_net_range import X, S, DECIDE, ENTER
from tools import net_aux as a, net_per as p, net_range as r, net_shadow as s
from tools import learned_priority as q, net_decode, net_link, net_choice_facts

# Round trip with a synthetic network, no local model needed.
AUX = dict(w1=[[1] * 12], b1=[0], w2=[[4], [7], [-9], [11]], b2=[0] * 4)
BOTH = parse(p.decide(option=r.option() + s.observe()))
PROBE = parse(p.bootstrap(MODEL, init=r.init(), extra=s.probe(AUX)))
PRODUCTION = (p.HEALTH, p.ACK, p.ARMED, p.FIRST, p.WIN, p.COUNT, p.CALLS,
              p.OLD, p.WANT, p.CHANGED, p.CHANGES, p.ELIGIBLE, p.MULTIPLE,
              *p.INPUTS, *p.SCORES, *p.READY, *range(r.ACTION, r.REDIRECTED + 1))


def answer(g):
    assert g[a.ACK] == 1
    g.update(zip(a.SCORES, net_decode.score(AUX, [g[i] for i in a.INPUTS])))
    g[a.ACK] = 2


def broken(g):
    answer(g)
    g[a.SCORES[-1]] -= 1000000


def silent(g):
    pass


class TestPassive(unittest.TestCase):
    def test_independent_cold_start(self):
        for initial in (0, -1):
            for callback in (answer, silent, broken):
                g = defaultdict(lambda: initial)
                execute(PROBE, g, seconds=0, extra=callback)
                self.assertEqual(g[p.HEALTH], 0)
                execute(PROBE, g, seconds=3, extra=callback)
                self.assertEqual(g[p.HEALTH], 1)
                self.assertEqual(g[s.HEALTH], int(callback is answer))
                self.assertEqual([g[i] for i in p.INPUTS], list(p.PROBES[-1]))
                self.assertEqual([g[i] for i in a.INPUTS], list(s.PROBE))

    def test_no_control_edge(self):
        extra = ''.join(s.probe(AUX) + s.intel() + s.observe())
        self.assertNotIn('up-jump', extra)
        self.assertNotIn('up-modify-sn', extra)
        for _, ops in parse(extra):
            for action in ops:
                name, *params = action.strip().strip('()').split()
                if name == 'xs-script-call':
                    self.assertEqual(params, ['"abChoice"'])
                    continue
                self.assertIn(name, ['up-get-fact', 'up-get-player-fact', 'up-modify-goal'])
                dest = int(params[0] if name == 'up-modify-goal' else params[-1])
                self.assertIn(dest, range(12120, 12152))
        xs = net_link.xs(MODEL, shadow=AUX).decode('ascii')
        self.assertEqual(xs.count('xsWriteInt('), 67)
        self.assertEqual(xs.count('void abChoice()'), 1)
        self.assertEqual(xs.count('void abNet()'), 1)
        with self.assertRaises(ValueError):
            net_link.extension(MODEL, shadow=AUX)

    def test_preserves_active_order_and_readback(self):
        rng = random.Random(670019)
        gather = parse(''.join(s.intel()) + p.rule([p.TRUE], p.BACK))
        for i in range(240):
            raw = [rng.randrange(-1, 360) for _ in range(3)] + [rng.randrange(0, 19) for _ in range(3)]
            raw += [35, X[2], X[2] + 1, X[3], X[3], 7, rng.randrange(0, 22)]
            facts = dict(zip(s.FACTS, raw[:12]))
            facts['target unit-type-count scout-cavalry-line'] = raw[-1]
            source = {p.HEALTH: 1, p.NOW: 812, p.FIRST: -1, p.WIN: -1, p.BEST: -500000000,
                      q.TYPE + q.TOP: 4, q.WEIGHTED + q.TOP: 7,
                      p.CALLS: 2, p.ACK: 2, s.HEALTH: int(i % 5 > 0)}
            source.update(zip(p.INPUTS, X))
            source.update(zip(p.SCORES, S))
            if i % 4 == 1:
                source[q.TYPE + 14] = 7
                source[q.WEIGHTED + 14] = 6
            old, obs = defaultdict(int, source), defaultdict(int, source)
            eligible = [] if i % 4 == 3 else [4, 7]
            callback = (answer, broken, silent)[i % 3]
            opts = dict(available=eligible, food=76 if i % 4 != 2 else 56, wood=40)
            execute(DECIDE, old, **opts)
            execute(gather, obs, facts=facts)
            execute(BOTH, obs, **opts, extra=callback, facts=facts)
            self.assertEqual([old[k] for k in PRODUCTION], [obs[k] for k in PRODUCTION])
            self.assertEqual(records(old), records(obs))
            self.assertEqual([obs[g] for g in range(12137, 12150)], raw)
            self.assertEqual(obs[s.OPTION], old[r.ACTION])
            self.assertEqual([obs[k] for k in a.INPUTS],
                             net_choice_facts.derive(X, raw + [0, 0])['x'])
            if callback is silent:
                self.assertEqual(obs[s.HEALTH], 0)
            for g in (old, obs):
                g.update({r.UNIT: 4, r.ARG: 4, r.ROW: 15})
                execute(ENTER, g)
            self.assertEqual((old[r.ARG], old[r.REDIRECTED]), (obs[r.ARG], obs[r.REDIRECTED]))

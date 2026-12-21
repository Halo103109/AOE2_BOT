"""Exercise generated 0.6.6 PER and its DUC boundary without a private source."""
from collections import defaultdict
import itertools
import json
import unittest

from tests.test_net_link import execute, parse, MODEL, records
from tools import net_per as p, net_range as r, learned_priority as q, net_link
from tools.net_guard import switch

DECIDE = parse(p.decide(option=r.option()))
ENTER = parse(r.before_duc())
MATCH = parse(p.observe_order(match=r.match()))
PACE = parse(''.join(r.pace()) + p.rule([p.TRUE], '(up-jump-direct c: 60000)'))


def bench(x, scores, *, food=75, wood=35, now=800, resume=0, archer=True, skirm=True,
          demand=1, unit=4, row=15):
    g = defaultdict(int, {p.NOW: now, p.FIRST: -1, p.WIN: -1, p.BEST: -500000000,
                          p.HEALTH: 1, p.CALLS: 6, p.ACK: 2, r.RESUME: resume,
                          q.TYPE + row: unit, q.WEIGHTED + row: demand})
    g.update(zip(p.INPUTS, x))
    g.update(zip(p.SCORES, scores))
    avail = {u for u, on in ((4, archer), (7, skirm)) if on}
    start = records(g)
    if execute(DECIDE, g, available=avail, food=food, wood=wood) != '6777':
        raise AssertionError('wrong return')
    if records(g) != start:
        raise AssertionError('single row queue edited')
    return g


X = [0, 0, 7, 1, 0, 0, 4, 3, 0, 0, 0, 0]
S = [20000, -1000, -14000, 10000]


class RangeTrial(unittest.TestCase):
    def test_offline_reference_and_emitted_rules(self):
        for bits in itertools.product((False, True), repeat=10):
            a, b, c, d, e, f, h, i, j, k = bits
            x = [*X]
            x[2], x[3], x[7] = 3 + int(b), 2 if c else 1, 1 + int(d)
            scores = [*S[:3], S[2] + int(e)]
            kw = dict(unit=4, row=15 if a else 14, food=74 + int(f), wood=34 + int(h),
                      now=800, resume=800 if i else 801, archer=j, skirm=k, demand=0)
            g = bench(x, scores, **kw)
            expected = switch(x, scores, row=kw['row'], unit=4, demand=0,
                              archer_ready=j, skirm_ready=k, food=kw['food'], wood=kw['wood'],
                              now=800, next_allowed=kw['resume'])
            self.assertEqual(bool(g[p.CHANGED]), expected, bits)
        self.assertEqual(bench(X, S, demand=-1)[p.CHANGED], 0)
        self.assertEqual(bench(X, S, unit=7)[p.CHANGED], 0)

    def test_existing_call_and_receipt(self):
        for success in (0, 1):
            g = bench(X, S)
            self.assertEqual([g[v] for v in (p.FIRST, p.WIN, p.OLD, p.WANT, p.CHANGED,
                                             p.MULTIPLE, p.ELIGIBLE)], [15, 15, 4, 7, 1, 1, 1])
            g[r.ROW], g[r.ARG], g[r.UNIT] = 15, 4, 4
            self.assertEqual(execute(ENTER, g), '_fcn_DUC_train')
            self.assertEqual([g[v] for v in (r.ARG, r.UNIT, r.RESUME, r.REDIRECTED)], [7, 4, 845, 1])
            g[15861] = success
            self.assertEqual(execute(MATCH, g), '6782')
            self.assertEqual([g[v] for v in (p.ISSUED, p.ISSUED_ALL, p.KIND, p.ARMED)],
                             [success, success, 3, 0])
            execute(ENTER, g)
            execute(MATCH, g)
            self.assertEqual((g[p.ISSUED], g[r.REDIRECTED]), (success, 1))

    def test_wrong_argument_must_not_be_credited(self):
        g = bench(X, S)
        g[r.ROW], g[r.ARG], g[r.UNIT] = 15, 93, 4
        execute(ENTER, g)
        self.assertEqual(g[r.ARG], 93)
        g[15861] = 1
        execute(MATCH, g)
        self.assertEqual((g[p.ISSUED], g[p.ISSUED_ALL], g[p.ARMED]), (0, 0, 0))

    def test_ordinary_orders(self):
        g = bench(X, S, food=74)
        self.assertEqual(g[p.WANT], 4)
        g[r.ROW], g[r.ARG], g[r.UNIT] = 15, 4, 4
        execute(ENTER, g)
        self.assertEqual(g[r.ARG], 4)
        g[15861] = 1
        execute(MATCH, g)
        self.assertEqual((g[p.ISSUED], g[p.ISSUED_ALL]), (0, 1))

    def test_pace_and_cold_start(self):
        g = defaultdict(lambda: -1)
        execute(parse(p.bootstrap(MODEL, init=r.init())), g)
        self.assertEqual(g[r.RESUME], 0)
        g[p.NOW], g[p.NEXT], g[q.TYPE + 15], g[q.WEIGHTED + 15] = 101, 104, 4, 0
        def run():
            return execute(PACE, g, available={4, 7}, food=75, wood=35)
        self.assertEqual(run(), '60000')
        self.assertEqual(run(), '6777')
        g[p.NOW], g[r.RESUME] = 102, 145
        self.assertEqual(run(), '6777')
        g[p.NOW] = 104
        self.assertEqual(run(), '60000')

    def test_release(self):
        receipt = json.loads(net_link.WIDE_LOCK.read_bytes())
        _, addr = net_link.extension(MODEL, wide=True)
        self.assertEqual(addr, receipt['addresses'])
        self.assertEqual(receipt['inventory']['rules'], addr[-1] + 1)
        self.assertLess(addr[-1], 10000)

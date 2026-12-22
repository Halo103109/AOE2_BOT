"""Execute the generated rules without shipping the private operator package."""
from collections import defaultdict
from itertools import product
import json
import unittest

from tests.test_net_link import execute, parse, records
from tests.test_net_range import DECIDE, ENTER, X
from tools import learned_priority as q, net_per as p, net_range as opt, net_ablation as pkg
from tools import net_ablation_per as a, net_house_wire as wire, net_housing_audit, net_ablation_session

parts = a.guarded_option()
parts.insert(1, a.choose().rsplit('(defrule', 1)[0])
MATCHED = parse(p.decide(option=parts))


def position(arm, *, rows, castle, favor, now=900, resume=0):
    x = [*X[:-1], 8*castle]
    g = defaultdict(int, {a.ARM: arm, p.NOW: now, opt.RESUME: resume, p.FIRST: -1,
                          p.WIN: -1, p.BEST: -500000000, p.CALLS: 19, p.HEALTH: 1, p.ACK: 2})
    g.update(zip(p.INPUTS, x))
    g.update(zip(p.SCORES, (70, 60, 0, favor)))
    for i, u in enumerate(rows):
        g[q.TYPE+15-i], g[q.WEIGHTED+15-i] = u, 50-i
    return g


class Ablation(unittest.TestCase):
    def test_exact_original_and_no_queue_leak(self):
        for rows, castle, favor, ready, wood, resume in product(
                ((4,), (4, 7), (4, 93, 38), (38, 4, 7), (7, 4), (93,), ()),
                (0, 1), (-1, 0, 1), ((4, 7), (4,), (7,), (4, 7, 38, 93)), (34, 35), (0, 901)):
            g = position(3, rows=rows, castle=castle, favor=favor, resume=resume)
            expected = g.copy()
            execute(DECIDE, expected, available=ready, food=75, wood=wood)
            for arm in (0, 1, 2, 3, -1, 9):
                actual = g.copy()
                actual[a.ARM] = arm
                self.assertEqual(execute(MATCHED, actual, available=ready, food=75, wood=wood), '6777')
                if arm == 3:
                    self.assertEqual(records(actual), records(expected))
                    self.assertEqual({k: v for k, v in actual.items() if k < a.ARM or k > a.RECHECK},
                                     {k: v for k, v in expected.items() if k < a.ARM or k > a.RECHECK})
                    continue
                self.assertEqual(records(actual), records(g))
                self.assertEqual(actual[p.WIN], actual[p.FIRST])
                allowed = (arm == 1 or arm == 2 and favor > 0)
                switch = bool(allowed and rows and rows[0] == 4 and not castle and
                              4 in ready and 7 in ready and wood >= 35 and not resume)
                self.assertEqual(actual[p.CHANGED], int(switch))
                self.assertEqual(actual[p.CHANGES], int(switch))
                actual.update({opt.ROW: 15, opt.UNIT: 4, opt.ARG: 4})
                self.assertEqual(execute(ENTER, actual), '_fcn_DUC_train')
                self.assertEqual(actual[opt.ARG], 7 if switch else 4)
                self.assertEqual(actual[opt.RESUME], 945 if switch else resume)

    def test_sampling_and_counted_denial(self):
        facts = {'housing-headroom 0': 1, 'population-cap 0': 200, 'population 0': 47,
                 'resource-amount amount-total-queued-count': 2, 'building-type-count house': 8,
                 'building-type-count-total house': 9, 'resource-amount amount-wood': 21}
        calls, frames = [], []
        g = defaultdict(lambda: -1, {p.SELF: 2, p.NOW: 4, p.HEALTH: 1})
        def record(name, state):
            self.assertEqual(name, '"abHouseRecord"')
            frames.append(wire.FRAME.pack(wire.HEAD, *(state[k] for k in a.TRACE), wire.TAIL))
        def run(text, allowed=False):
            return execute(parse(text), g, facts=facts, observe=record, can_house=allowed,
                           house_ops=calls)
        self.assertEqual(run(a.sample('rule')), '8719')
        run(a.sample('rule'))
        self.assertEqual(len(frames), 1)
        self.assertEqual(run(a.attempt()), '_fcn_buildIf')
        self.assertEqual(run(a.fail()), '5981')
        self.assertEqual([g[a.ATTEMPTS], g[a.FAILURES], g[a.DENIED], g[a.RETRIES]], [1,1,1,1])
        self.assertEqual(calls[-1], 8)
        g[p.NOW] += 1
        run(a.sample('rule'))
        carry, rows = wire.split(b''.join(frames))
        self.assertEqual(carry, b'')
        self.assertEqual((rows[-1]['arm'], rows[-1]['cap_left']), (1, 153))
        self.assertEqual(net_housing_audit.summarize(rows)[0]['failures'], 1)
        for dt, ready, cap, room in ((8, False, 200, 1), (40, True, 200, 1),
                                      (80, False, 47, 1), (120, False, 200, 3)):
            g[p.NOW] = 4 + dt
            facts.update({'population-cap 0': cap, 'housing-headroom 0': room})
            run(a.attempt(), ready)
            run(a.fail())
            self.assertEqual(calls[-1], 35)
        self.assertEqual((g[a.RETRIES], g[a.DENIED], g[a.FAILURES]), (1, 4, 5))
        self.assertEqual(calls.count('chat'), 2)

    def test_signatures_and_layout(self):
        self.assertEqual(len(a.TRACE), len(wire.FIELDS))
        self.assertEqual(len(a.ARMS), len(wire.ARMS))
        self.assertEqual(len(set(a.TRACE)), 14)
        self.assertFalse(set(range(a.ARM, a.RECHECK+1)) & set(p.TRACE))
        layouts = [pkg.layout(name) for name in a.ARMS]
        for addresses, body in layouts:
            self.assertEqual(addresses, [9219, 9226, 9232, 9235, 9240])
            self.assertEqual(body.count(b'(defrule'), 21)
        with self.assertRaises(ValueError):
            pkg.layout('other')
        with self.assertRaises(ValueError):
            pkg.build(b'not the authenticated release')

    def test_recorded_order_authority(self):
        frame = dict(kind=2, first=15, win=15, x=X, scores=[0,0,1,0],
                     old=4, want=7, issued=0, changes=1, changed=1)
        rows = [dict(frame=frame, raw=[0]*13+[2])]
        self.assertEqual(net_ablation_session.guard(rows, 'rule')['option_changes'], 1)
        for risk in ('off', 'net', 'full'):
            with self.assertRaises(ValueError):
                net_ablation_session.guard(rows, risk)
        frame.update(scores=[0,0,0,1])
        self.assertEqual(net_ablation_session.guard(rows, 'net')['option_changes'], 1)
        frame.update(x=X[:-1]+[8])
        with self.assertRaises(ValueError):
            net_ablation_session.guard(rows, 'net')
        self.assertEqual(net_ablation_session.guard(rows, 'full')['option_changes'], 1)
        frame.update(changed=0, changes=0, want=4, win=14)
        rows[0]['raw'][13] = 0
        with self.assertRaises(ValueError):
            net_ablation_session.guard(rows, 'off')

    def test_all_archives_when_parent_available(self):
        if not pkg.link.ARC_ARCHIVE.exists():
            self.skipTest('local licensed input unavailable')
        packs, data = pkg.build(pkg.link.ARC_ARCHIVE.read_bytes())
        self.assertEqual(data, json.loads(pkg.LOCK.read_bytes()))
        self.assertEqual(set(packs), set(a.ARMS))
        self.assertEqual(len(set(packs.values())), 4)
        self.assertEqual(len({v['normalized_sha256'] for v in data['arms'].values()}), 1)

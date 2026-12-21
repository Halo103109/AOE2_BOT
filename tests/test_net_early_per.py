"""Run the actual before-DUC code in the small PER interpreter."""
from collections import defaultdict
import unittest

from tests.test_net_link import execute, parse
from tests.test_net_early_wire import MODEL, V
from tools import net_per as p, net_range as r, net_raid_per as old
from tools import net_early_per as per, net_early_wire as wire, net_decode

BODY = parse(old.before(9123, aligned=True, observe=per.observe()))


def interpret_order(values, *, enemy=3, age=1, team=(True, True, True), civ=7, available=(4, 7),
               model=MODEL, fail=False, change=None):
    a, b, enemy4, enemy7, spear, scout, food, wood, gold, vf, vw, vg = values
    g = defaultdict(lambda: -1, {p.HEALTH: 1, p.SELF: 2, p.NOW: 937, p.CALLS: 8, p.ARMED: 0,
                                r.RESUME: 0, per.HEALTH: 1, r.UNIT: 4, r.ARG: 4, r.ROW: 15,
                                old.ORDERS: 7, 2: 9123, 8: 1})
    g.update(change or {})
    prev = dict(g)
    state = {'363': enemy, 'sn-target-player': 6}
    facts = {'civilization 0': civ, 'unit-type-count archer-line': a, 'unit-type-count skirmisher-line': b,
             'unit-type-count-total villager-food': vf, 'unit-type-count-total villager-wood': vw,
             'unit-type-count-total villager-gold': vg, 'target unit-type-count archer-line': enemy4,
             'target unit-type-count skirmisher-line': enemy7, 'target unit-type-count spearman-line': spear,
             'target unit-type-count scout-cavalry-line': scout, 'resource-amount amount-food': food,
             'resource-amount amount-wood': wood, 'resource-amount amount-gold': gold}
    calls = []
    def observe(name, g):
        assert state['sn-target-player'] == 6
        calls.append(name)
        if name == '"abEarly"' and not fail:
            y = net_decode.score(model, [g[k] for k in per.xs.INPUTS])
            g.update(zip(per.xs.SCORES, y, strict=True))
            g[per.xs.ACK] = 2
    ret = execute(BODY, g, available=available, food=food, wood=wood, nearest=True,
                  age=age, team=team, obj={'object_data-train-queue-length': 0},
                  facts=facts, strategy=state, observe=observe)
    assert ret == '709' and state['sn-target-player'] == 6
    assert all(g[k] == v for k, v in prev.items() if k != per.HEALTH)
    return g, calls


class EarlyNative(unittest.TestCase):
    def test_values(self):
        for f in (25, 62, 68, 69, 74, 75, 160, 161):
            for w in (25, 26, 34, 35, 150, 151):
                for gold in (44, 45, 59, 60, 180, 181):
                    values = V[:6] + [f, w, gold] + V[9:]
                    valid = (f < 75 or w < 35) and f <= 160 and 26 <= w <= 150 and 45 <= gold <= 180
                    g, calls = interpret_order(values)
                    self.assertEqual(calls, ['"abEarly"', '"abEarlyRecord"'])
                    self.assertEqual([g[k] for k in per.RAW], values)
                    self.assertEqual([g[k] for k in per.xs.INPUTS], wire.derive(values))
                    self.assertEqual(g[per.VALID], valid)
                    self.assertEqual(g[per.RESERVED], valid and f >= 69)
                    self.assertEqual(g[per.ADVICE], valid and f >= 69)
                    self.assertEqual(g[per.SERIAL], 8)

    def test_original_and_diplomacy(self):
        for cfg in (dict(enemy=0), dict(enemy=9), dict(team=(False, True, True)),
                    dict(team=(True, False, True)), dict(team=(True, True, False))):
            g, calls = interpret_order(V, **cfg)
            self.assertEqual(calls, ['"abEarlyRecord"'])
            self.assertEqual(g[per.ADVICE], 0)
            self.assertEqual([g[k] for k in per.ROSTER[2:]], [-1]*4)
        for cfg in (dict(civ=6), dict(available=(4,)), dict(change={r.RESUME: 938}),
                    dict(change={r.ARG: 7}), dict(change={r.ROW: 3})):
            g, calls = interpret_order(V, **cfg)
            self.assertEqual(len(calls), 2)
            self.assertEqual((g[per.ADVICE], g[per.VALID]), (0, 0))
        for cfg in (dict(age=0), dict(age=2), dict(change={r.UNIT: 7}), dict(change={2: 123})):
            self.assertFalse(interpret_order(V, **cfg)[1])
        g, _ = interpret_order(V, fail=True, change={per.xs.SCORES[3]: 10})
        self.assertEqual((g[per.ADVICE], g[per.HEALTH], g[p.HEALTH]), (0, -1, 1))

"""Replay the generated observer through the selected-object and branch hooks."""
from collections import defaultdict
import unittest

from tests.test_net_link import execute, parse
from tests.test_net_fire_per import respond
from tests.test_net_raid_per import score, villager
from tools import (net_arc as arc, net_arc_per as observer, net_arc_wire as wire, net_decode,
                   net_raid_per as old, net_raid_wire, net_fire_per as fire, net_per as per)

XS = observer.xs
M = dict(w1=[[1]*12], b1=[0], w2=[[1], [2], [0], [0]], b2=[0]*4)

TARGET = parse(old.target(aligned=True))
SCAN = parse(fire.scan(encounter=old.encounter(aligned=True)+observer.encounter(), point=old.FX))


def run_case(c, model=M, *, sequence=False, change=None, fail=False):
    u, f = c['upgrade'], c['fort']
    g = defaultdict(int, {
        per.SELF: 4, per.NOW: 3, old.HEALTH: 1, fire.HEALTH: 1, 4: 2293, 15944: 904,
        106: 0, 300: 128, 296: 0, 375: 4, 309: 6, 84: 1000, 85: 3000,
        363: 3000, 364: 3000, old.FX: 3000+c['d'], old.FY: 3000, 15951: 310,
        343: 12, 344: c['n'], 345: arc.LINE[u], 346: u, 374: 1, fire.MAJORITY: c['n'],
        15901: 952 if f == 79 else f, 15942: f, 15938: c['reach'], 15940: c['crew'],
        405: c['workers']+c['army'], 407: c['army'], old.NEAR: -1})
    stream = []
    def observe(name, g):
        if name == '"abArc"' and not (fail and g[per.NOW] > 3):
            g[XS.ACK] = 2
            g.update(zip(XS.SCORES, net_decode.score(model, [g[i] for i in XS.INPUTS]), strict=True))
        if name == '"abArcRecord"':
            stream.append(wire.FRAME.pack(observer.HEAD, *(g[k] for k in observer.TRACE), observer.HEAD+1))
    def record(name, g):
        score(name, g)
        if name == '"abRaid"':
            g[old.xs.SCORES[2]], g[old.xs.SCORES[3]] = 0, 0
        if name == '"abRaidRecord"':
            head = net_raid_wire.ALIGNED_RAID
            stream.append(net_raid_wire.FORMAT[head].pack(head, *(g[k] for k in old.ALIGNED_TRACE), head+1))
    if sequence:
        probe = parse(''.join(observer.probe(model)) + per.rule([per.TRUE], fire.jump(1)))
        assert execute(probe, g, observe=observe) == '1'
    else:
        g[observer.HEALTH] = 1
    g[per.NOW] = 1100
    g[fire.SERIAL] = 15
    assert execute(TARGET, g, obj=villager(*c['offset'])) == '2411'
    g[old.WORKERS] = c['workers']
    g[old.TX], g[old.TY] = g[old.FX]//100, g[old.FY]//100
    g.update(change or {})
    assert execute(SCAN, g, fire=respond, raid=record, observe=observe, nearest=True) == '2427'
    if sequence:
        for stage in (2, 3, 4):
            code = parse(observer.phase(stage)+per.rule([per.TRUE], fire.jump(1)))
            execute(code, g, observe=observe)
            execute(code, g, observe=observe)
    return g, b''.join(stream)


class ArcHook(unittest.TestCase):
    def test_alignment(self):
        count = 0
        for rows in arc.design().values():
            for c in rows:
                g, _ = run_case(c)
                self.assertEqual(g[observer.DECISIONS], 1)
                self.assertEqual([g[k] for k in XS.INPUTS], arc.vector(c))
                self.assertEqual(g[15951], 310)
                self.assertEqual(g[old.FY], 3000)
                count += 1
        self.assertEqual(count, 3200)

    def test_phases_and_recovery(self):
        c = arc.batch('train', 0)[0]
        g, stream = run_case(c, sequence=True)
        older, rows = wire.split(stream)
        _, cases, _ = net_raid_wire.split(older)
        result = wire.summarize(rows, cases, M)
        self.assertEqual([result[k] for k in ('groups', 'entered', 'checked', 'timers')], [1]*4)
        self.assertEqual(result['advice'], {'burst': 1})
        self.assertEqual(result['barriers'], {'open': 1})
        self.assertEqual(result['barrier_mismatch'], 0)
        self.assertEqual(result['bearings'], {'away': 1})
        self.assertEqual(result['phases']['burst_timers'], 1)
        self.assertEqual(wire.barrier(dict(rows[2], flag_c=1 << 24)), 'flags')
        self.assertEqual(wire.barrier(dict(rows[2], group_mode=2, order_mode=1)), 'mode')
        self.assertEqual(wire.waypoint(dict(rows[3], py=4000, px=3000), cases[-1]), 'side')
        for invalid in (stream[:-1], stream[1:], stream[:wire.FRAME.size]+stream[-wire.FRAME.size:-2]):
            with self.assertRaises(ValueError):
                wire.split(invalid)
        with self.assertRaises(ValueError):
            wire.summarize(rows[:2]+rows[3:], cases, M)
        rows[1]['x'][5] += 1
        with self.assertRaises(ValueError):
            wire.summarize(rows, cases, M)
        g, _ = run_case(c, fail=True)
        self.assertEqual([g[k] for k in (observer.HEALTH, old.HEALTH, fire.HEALTH)], [-1, 1, 1])

    def test_no_advice_out_of_scope(self):
        for update in ({405: 0}, {fire.MAJORITY: 0}, {346: 999}, {15938: 1000}, {374: 3}):
            g, _ = run_case(arc.batch('train', 0)[0], change=update)
            self.assertEqual(g[observer.DECISIONS], 0)
        with self.assertRaises(ValueError):
            observer.verify(b'(defconst native 12527)')
        observer.verify(b'(up-modify-goal 45 c:= 12536)')

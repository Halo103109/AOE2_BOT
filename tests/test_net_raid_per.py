"""Public, synthetic end-to-end checks for the AB-NetF observation hooks."""
from collections import defaultdict
from hashlib import sha256
import json
import struct
import unittest

from tests.test_net_link import MODEL, execute, parse
from tests.test_net_shadow import AUX
from tests.test_net_fire_per import goals, respond
from tools import net_decode, net_emit, net_fire_per as fire, net_link, net_raid
from tools import net_raid_per as r, net_raid_wire as wire, net_range, net_per as p

SCAN = parse(fire.scan(encounter=r.encounter()))
TARGET = parse(r.target())


def scene(case):
    g = goals(case)
    g.update({4: 2293, 15944: 904, 363: 3000, 364: 3000, 15950: 3000 + case['d'],
              15951: 3000, r.HEALTH: 1, r.NEAR: -1, fire.MAJORITY: case['n']})
    return g


def villager(dx, dy, hp=25):
    return {'tile': [30 + dx//100, 30 + dy//100], 'object_data-hitpoints': hp,
            'object_data-precise-x': 3000 + dx, 'object_data-precise-y': 3000 + dy}


def score(name, g):
    if name == '"abRaid"':
        g[r.xs.ACK] = 2
        g.update(zip(r.xs.SCORES, net_decode.score(AUX, [g[i] for i in r.xs.INPUTS])))


class RaidHooks(unittest.TestCase):
    def test_design(self):
        count = 0
        for cases in net_raid.design().values():
            for case in cases:
                g = scene(case)
                self.assertEqual(execute(TARGET, g, obj=villager(*case['offset'])), '2411')
                g[r.WORKERS] = case['workers']
                self.assertEqual(execute(SCAN, g, fire=respond, raid=score, nearest=True), '2427')
                self.assertEqual([g[i] for i in r.xs.INPUTS], net_raid.vector(case))
                self.assertEqual((g[r.DECISIONS], g[r.KIND], g[r.EVENTS]), (1, 1, 1))
                count += 1
        self.assertEqual(count, 4800)

    def test_nearest_live_visible_worker_before_filter_only(self):
        g = scene(net_raid.design()['train', 0][0])
        for ret, cls, hp, visible, dx in (
                (2306, 904, 25, True, 1), (2293, 905, 25, True, 1),
                (2293, 904, 0, True, 1), (2293, 904, 1, False, 1),
                (2293, 904, 25, True, 340), (2293, 904, 25, True, 170),
                (2293, 904, 25, True, 250)):
            g.update({4: ret, 15944: cls})
            execute(TARGET, g, obj=villager(dx, 0, hp), visible=visible)
        self.assertEqual([g[i] for i in (r.NEAR, r.WX, r.WY, r.WORKERS, r.TARGETS)],
                         [170, 3170, 3000, 3, 3])
        execute(SCAN, g, fire=respond, raid=score, visible=False, nearest=True)
        self.assertEqual((g[r.TO_FORT], g[r.DECISIONS]), (-1, 0))
        execute(SCAN, g, fire=respond, raid=lambda *_: None, nearest=True)
        self.assertEqual((g[r.HEALTH], g[r.DECISIONS]), (-1, 0))
        execute(SCAN, g, fire=respond, raid=score, nearest=True)
        self.assertEqual(g[r.DECISIONS], 0)

    def test_order_sites_and_original_caller(self):
        for caller, row, tag, active in ((9049, 9, 6782, 1), (9049, 8, 6782, 0),
                                         (6020, 9, 6020, 0), (6802, 9, 6802, 0)):
            g = defaultdict(int, {2: caller, p.HEALTH: 1, p.ARMED: 1, p.FIRST: 9,
                                  net_range.ROW: row, net_range.ARG: 7, net_range.UNIT: 4,
                                  net_range.ACTION: 3})
            prior = g.copy()
            facts = dict(zip(r.s.FACTS, (78, 44, 80)))
            self.assertEqual(execute(parse(r.before(9049)), g, available=(4, 7), facts=facts,
                                     obj={'object_data-train-queue-length': 2}), '709')
            seen = []
            self.assertEqual(execute(parse(r.after()), g, raid=lambda n, _: seen.append(n)), '712')
            self.assertEqual(seen, ['"abOrderRecord"'])
            self.assertEqual([g[i] for i in (r.ORDERS, r.RETURN, r.ACTIVE, r.STATE, r.QLEN,
                                             r.CAN4, r.SITE7, r.FOOD, r.WOOD, r.GOLD)],
                             [1, tag, active, active*3, 2, 1, 1, 78, 44, 80])
            self.assertTrue(all(g[k] == v for k, v in prior.items()))

    def test_preserve_native_geometry(self):
        cap = parse(p.rule([p.TRUE], *r.CAPTURE.splitlines(), fire.jump(1)))
        scan = parse(fire.scan(encounter=r.encounter(aligned=True), point=r.FX))
        target = parse(r.target(aligned=True))
        count = 0
        for cases in net_raid.design().values():
            for case in cases:
                g = scene(case)
                w = villager(*case['offset'])
                self.assertEqual(execute(target, g, obj=w), '2411')
                self.assertEqual([g[r.W_TILE_X], g[r.W_TILE_Y]], w['tile'])
                g[r.WORKERS] = case['workers']
                building = villager(case['d'], 0)
                self.assertEqual(execute(cap, g, obj=building), '1')
                g[15951] = 310
                self.assertEqual(execute(scan, g, fire=respond, raid=score, nearest=True), '2427')
                self.assertEqual([g[i] for i in r.xs.INPUTS], net_raid.vector(case))
                self.assertEqual([g[r.TX], g[r.TY]], building['tile'])
                self.assertEqual((g[15951], g[r.FY], g[fire.DISTANCE]), (310, 3000, case['d']))
                count += 1
        self.assertEqual(count, 4800)

    def test_audit_only(self):
        with self.assertRaises(ValueError):
            net_link.extension(MODEL, wide=True, aligned=True)
        with self.assertRaises(ValueError):
            net_link.extension(MODEL, wide=True, fire=AUX, raid=AUX, aligned=True)
        opt = dict(wide=True, shadow=AUX, fire=AUX, raid=AUX)
        old, addr = net_link.extension(MODEL, **opt)
        body, new = net_link.extension(MODEL, aligned=True, **opt)
        self.assertEqual(new[-1]-addr[-1], 5)
        self.assertNotIn(b'action-train', body)
        self.assertEqual(old.count(b'abNet"'), body.count(b'abNet"'))
        g = defaultdict(int, {2: new[2], 8: 1, p.HEALTH: 1, p.SELF: 2, p.NOW: 900,
                              r.FY: 4110, 15951: 400, r.TY: 41, r.W_TILE_Y: 38})
        facts = dict(zip(r.s.FACTS, (62, 30, 80)))
        self.assertEqual(execute(parse(r.before(new[2], aligned=True)), g,
                                 available=(4, 7), facts=facts, food=62, wood=30,
                                 obj={'object_data-train-queue-length': 0}), '709')
        def pack(head, fields):
            return wire.FORMAT[head].pack(head, *[g[k] for k in fields], head+1)
        blob = pack(wire.ALIGNED_RAID, r.ALIGNED_TRACE) + pack(wire.ALIGNED_ORDER, r.ALIGNED_ORDER)
        self.assertEqual(len(blob), 216 + 120)
        old, rows, orders = wire.split(blob)
        self.assertFalse(old)
        self.assertEqual([rows[0][k] for k in ('fy', 'tile_y', 'worker_tile_y', 'reused_y')],
                         [4110, 41, 38, 400])
        self.assertEqual([orders[0][k] for k in wire.ESCROW], [0, 0, 1, 1, 1, 0])
        for extra in (pack(wire.RAID, r.TRACE), pack(wire.ORDER, r.ORDER)):
            with self.assertRaises(ValueError):
                wire.split(blob + extra)

    def test_layout_and_recovery(self):
        roles = dict(wide=True, shadow=AUX, fire=AUX, raid=AUX)
        body, addr = net_link.extension(MODEL, **roles)
        self.assertEqual(len(addr), 12)
        self.assertLess(addr[-1], 10000)
        self.assertEqual((len(r.TRACE), len(r.ORDER)), (46, 22))
        self.assertNotIn(b'action-train', body)
        with self.assertRaises(ValueError):
            net_link.extension(MODEL, wide=True, raid=AUX)
        for section in [r.before(addr[2]), r.after(), r.target(), *r.encounter(), *r.probe(AUX)]:
            for _, ops in parse(section):
                for action in ops:
                    op, *args = action.strip().strip('()').split()
                    if op.startswith('up-get-') or op == 'up-modify-goal':
                        goal = args[0] if op == 'up-modify-goal' else args[-1]
                        self.assertIn(int(goal), range(12300, 12352))
                    else:
                        self.assertIn(op, ('up-jump-direct', 'xs-script-call'))
        sample = b'; Rule #1\r\n\t(defrule\r\n\t\t(true)\r\n\t\t=>\r\n\t\t(do-nothing))\r\n\t'
        raw = sample + b'; Rule #2\r\n'
        opts = {1: sha256(sample).hexdigest()}, {1: (fire.jump(6),)}
        patched = fire.extend(raw, *opts, False, prefaces={1: r.TILE})
        self.assertEqual(fire.extend(patched, *opts, True, prefaces={1: r.TILE}), raw)
        with self.assertRaises(ValueError):
            fire.extend(patched.replace(b'position-curr-object', b'wrong'), *opts, True, prefaces={1: r.TILE})

    def test_xs_and_binary(self):
        model = dict(AUX, b2=[12312, 12100, 12216, 0])
        source = r.xs.render(model)
        self.assertEqual(r.xs.decode(source), model)
        self.assertEqual(net_emit.score(model, r.PROBE), net_decode.score(r.xs.decode(source), list(r.PROBE)))
        for old in ('abRaid', 'xsGetGoal(12300)', 'xsSetGoal(12312, '):
            self.assertIn(old, source)
            with self.assertRaises(ValueError):
                r.xs.decode(source.replace(old, old+'1', 1))
        g = defaultdict(int, {p.SELF: 2, p.NOW: 321, r.KIND: 2, r.WX: 831, r.ORDERS: 33,
                              r.xs.SCORES[0]: wire.ORDER, r.xs.INPUTS[-1]: wire.RAID})
        parts = []
        for head, schema in ((wire.RAID, r.TRACE), (wire.ORDER, r.ORDER)):
            parts.append(wire.FORMAT[head].pack(head, *[g[k] for k in schema], head+1))
        legacy = struct.pack('<40i', 68021601, 2, 100, *([0]*36), 68021602)
        blob = parts[0] + legacy + parts[1]
        old, raids, orders = wire.split(memoryview(blob))
        self.assertEqual(legacy, old)
        self.assertEqual((raids[0]['x'][-1], raids[0]['scores'][0]), (wire.RAID, wire.ORDER))
        self.assertEqual((raids[0]['wx'], orders[0]['order_serial']), (831, 33))
        for bad in (blob[1:], blob[:-1], blob+b'!', blob[:-4]+bytes(4),
                    blob[:4]+bytes(4)+blob[8:], blob[:12]+struct.pack('<i', 99)+blob[16:]):
            with self.assertRaises(ValueError):
                wire.split(bad)

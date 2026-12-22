from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path
import unittest

from tools import learned_priority as q, native_inventory, net_decode, net_emit
from tools import net_link as link, net_per as p

ROOT = Path(__file__).resolve().parents[1]
MODEL = dict(w1=[[1] + [0] * 11], b1=[-1], w2=[[2], [-1], [3], [0]], b2=[0] * 4)


def parse(text):
    parts = []
    for chunk in text.split('(defrule\n')[1:]:
        facts, actions = chunk.strip()[:-1].split('=>')
        parts.append((facts.strip().splitlines(), actions.strip().splitlines()))
    return parts


DECISION, ORDER, INIT = (parse(t) for t in (p.decide(), p.observe_order(), p.bootstrap(MODEL)))


def execute(parts, goals, available=(), reply=True, seconds=10, seat=2, *,
            food=0, wood=0, extra=None, facts=None, distance=None, fire=None, nearest=False,
            obj=None, visible=True, raid=None, observe=None, strategy=None, age=1, team=(True, True, True),
            can_house=False, house_ops=None):
    """Small interpreter for the generated queue and self-test, no base script."""
    g = goals
    def fact(expr):
        if expr.strip().startswith('(not '):
            return not fact(expr.strip()[5:-1])
        if expr.strip().startswith('(or '):
            return any(fact(a) for a in expr.strip()[4:-1].split(') ('))
        name, *args = expr.strip().strip('()').split()
        if name == 'current-age':
            assert args[1] == 'feudal-age'
            return {'c:<': age < 1, 'c:>': age > 1}[args[0]]
        if name in ('player-in-game', 'stance-toward', 'players-stance'):
            assert args[0] == 'target'
            return team[('player-in-game', 'stance-toward', 'players-stance').index(name)]
        if name == 'up-can-build':
            assert args == ['_true_', 'c:', 'house']
            return can_house
        if name == 'true':
            return True
        if name in ('food-amount', 'wood-amount'):
            assert args[0] == '>='
            return (food if name == 'food-amount' else wood) >= int(args[1])
        if name in ('up-train-site-ready', 'up-can-train'):
            return int(args[-1]) in available
        if name == 'up-point-explored':
            assert args[1:] == ['c:==', 'explored-visible']
            return visible
        if name == 'up-object-data':
            assert args == ['object_data-hitpoints', 'c:<', '1']
            return obj[args[0]] < 1
        assert name == 'up-compare-goal', name
        lhs, op, rhs = args
        a, b = g[int(lhs)], g[int(rhs)] if op[0] == 'g' else int(rhs)
        return {'==': a == b, '!=': a != b, '>': a > b, '<': a < b, '>=': a >= b, '<=': a <= b}[op[2:]]
    for checks, ops in parts:
        if all(fact(expr) for expr in checks):
            for expr in ops:
                name, *args = expr.strip().strip('()').split()
                if name == 'up-jump-direct':
                    return args[-1]
                if name in ('up-get-fact', 'up-get-player-fact'):
                    if args[0] == 'game-time':
                        g[int(args[-1])] = seconds
                    elif facts is not None:
                        g[int(args[-1])] = facts[' '.join(args[:-1])]
                    else:
                        g[int(args[-1])] = seat
                elif name == 'up-modify-sn':
                    assert args[:2] == ['sn-target-player', 'g:=']
                    strategy[args[0]] = g[int(args[2])]
                elif name == 'up-modify-goal':
                    dest, op, arg = args
                    d = int(dest)
                    if op == 's:=':
                        x = strategy[arg]
                    elif arg in ('my-player-number', 'with-escrow'):
                        assert op[0] == 'c'
                        x = seat if arg == 'my-player-number' else 0
                    else:
                        x = g[int(arg)] if op[0] == 'g' else int(arg)
                    if op == 'c:/':
                        g[d] = round(g[d] / x) if nearest else g[d] // x
                    else:
                        g[d] = {'=': x, '+': g[d] + x, '-': g[d] - x, '*': g[d] * x,
                                'min': min(g[d], x), 'max': max(g[d], x)}[op[2:]]
                elif name == 'up-get-point':
                    assert args[0] == 'position-curr-object'
                    g[int(args[1])], g[int(args[1]) + 1] = obj['tile']
                elif name == 'up-get-object-data':
                    g[int(args[1])] = obj[args[0]]
                elif name == 'up-get-point-distance':
                    if distance is not None:
                        assert args[:-1] == ['vec223', 'vec2Tmp446']
                        g[int(args[-1])] = distance
                    else:
                        from math import hypot
                        points = {'vec223': 363, 'vec2Tmp446': 15950}
                        a, b = (int(points.get(k, k)) for k in args[:2])
                        g[int(args[-1])] = round(hypot(g[a] - g[b], g[a+1] - g[b+1]))
                elif name == 'up-set-timer':
                    assert args[:3] == ['c:', '21', 'c:']
                    house_ops.append(int(args[3]))
                elif name == 'chat-to-all':
                    house_ops.append('chat')
                elif name == 'xs-script-call':
                    if args[0] in ('"abEarly"', '"abEarlyRecord"', '"abArc"', '"abArcRecord"',
                                    '"abHouseRecord"') and observe:
                        observe(args[0], g)
                    elif args[0] in ('"abRaid"', '"abRaidRecord"', '"abOrderRecord"') and raid is not None:
                        raid(args[0], g)
                    elif args[0] in ('"abFire"', '"abFireRecord"') and fire is not None:
                        fire(args[0], g)
                    elif args[0] == '"abChoice"' and extra is not None:
                        extra(g)
                    elif args[0] == '"abNet"' and reply and g[p.ACK] == 1:
                        g.update(zip(p.SCORES, net_decode.score(MODEL, [g[i] for i in p.INPUTS])))
                        g[p.ACK] = 2
                    else:
                        assert args[0] == '"abRecord"' or not reply
                else:
                    assert name == 'up-chat-data-to-all', name
    raise AssertionError('fell through into next function')


def records(goals):
    return [tuple(goals[c + i] for c in q.COLUMNS) for i in range(16)]


class PerBridge(unittest.TestCase):
    def test_self_test_and_failure_latch(self):
        for ok in (False, True):
            g = defaultdict(int)
            self.assertEqual(execute(INIT, g, reply=ok), '_fcn_script_body_')
            self.assertEqual(g[p.HEALTH], 1 if ok else -1)
            self.assertEqual(execute(INIT, g), '_fcn_script_body_')
            self.assertEqual(g[p.HEALTH], 1 if ok else -1)
        text = p.collect()
        self.assertLess(text.index(p.eq(p.HEALTH, 1, '!=')), text.index('xs-script-call'))
        self.assertLess(text.index(p.eq(p.SEEN, 0)), text.index('xs-script-call'))
        self.assertIn(p.eq(p.ACK, 2, '!='), text)
        self.assertIn('(up-modify-sn sn-target-player g:= 12004)', text)

    def test_de_cold_start_and_durable_self_test(self):
        for default in (-1, 0):
            for ok in (False, True):
                g = defaultdict(lambda: default)
                execute(INIT, g, reply=ok, seconds=0)
                self.assertEqual((g[p.STAMP], g[p.HEALTH]), (p.INITIALIZED, 0))
                execute(INIT, g, reply=ok, seconds=3, seat=7)
                self.assertEqual((g[p.SELF], g[p.HEALTH]), (7, 1 if ok else -1))
                if ok:
                    frame = [g[p.LAST + i] for i in range(21)]
                    self.assertEqual(frame[:5], [1, 7, 3, 0, 2])
                    self.assertEqual(frame[5:17], list(p.PROBES[-1]))
                g[p.CALLS] = 37
                execute(INIT, g, reply=not ok, seconds=1200)
                self.assertEqual((g[p.CALLS], g[p.HEALTH]), (37, 1 if ok else -1))
                self.assertEqual(g[p.SELF], 7)

    def test_all_unit_orders_mask_and_ties(self):
        for ids in permutations(p.UNITS):
            for bits in range(16):
                g = defaultdict(int, {p.FIRST: -1, p.WIN: -1, p.BEST: -500000000,
                                      p.INPUTS[-1]: 8, p.ACK: 2})
                scores = [6, 6, -2, 11]
                g.update(zip(p.SCORES, scores))
                legal = [u for j, u in enumerate(p.UNITS) if bits & (1 << j)]
                for i, unit in zip((15, 10, 5, 0), ids):
                    for c, value in zip(q.COLUMNS, (unit, i - 3, -1 if i == 15 else 1 + i)):
                        g[c + i] = value
                before = records(g)
                options = [i for i in (10, 5, 0) if before[i][0] in legal]
                self.assertEqual(execute(DECISION, g, legal), '6777')
                if options:
                    top = options[0]
                    win = max(options, key=lambda i: scores[p.UNITS.index(before[i][0])])
                    self.assertEqual((g[p.FIRST], g[p.WIN]), (top, win))
                    before[top], before[win] = before[win], before[top]
                    self.assertEqual(g[p.WANT], before[top][0])
                    self.assertEqual(g[p.CHANGED], int(top != win))
                self.assertEqual(g[p.ARMED], int(bool(options)))
                self.assertEqual(records(g), before)
                self.assertEqual(g[p.ELIGIBLE], int(bool(options)))
                self.assertEqual(g[p.MULTIPLE], int(len(options) > 1))

    def test_issue_needs_matching_return(self):
        for index, unit, result, moved in ((5, 7, 1, 1), (6, 7, 1, 1), (5, 38, 1, 1),
                                           (5, 7, 0, 1), (5, 7, 1, 0)):
            g = defaultdict(int, {p.ARMED: 1, p.FIRST: 5, p.WANT: 7, p.CHANGED: moved,
                                  40: index, 84: unit, 15861: result})
            self.assertEqual(execute(ORDER, g), '6782')
            self.assertEqual(execute(ORDER, g), '6782')
            self.assertEqual(g[p.ISSUED], int(index == 5 and unit == 7 and result and moved))

    def test_base_offsets_and_no_new_orders(self):
        body, addr = link.extension(MODEL)
        self.assertEqual(addr[0], 8716)
        self.assertEqual(native_inventory.checked(body)['footprints']['direct_orders'], 0)
        fake = b'\r\n'.join((link.START, link.base.OLD_ID,
                              p.RETURN.encode(), link.base.ANCHOR, link.ORDER, link.base.END))
        self.assertEqual(link.patch(link.patch(fake, MODEL), MODEL, reverse=True), fake)
        with self.assertRaises(ValueError):
            link.patch(fake.replace(link.ORDER, b''), MODEL)
        self.assertEqual(net_decode.decode(net_emit.render(MODEL)), MODEL)
        self.assertIn('xsCreateFile(true)', p.logger())
        self.assertNotIn('xsRead', p.logger())

    def test_actual_release_if_available(self):
        if not (link.SOURCE.exists() and link.MODEL.exists()):
            self.skipTest('local source and weights needed')
        model = link.read_model(link.MODEL)
        blob = link.assemble(link.SOURCE.read_bytes(), model)
        release = link.receipt(blob, model)
        self.assertEqual(release, json.loads(link.LOCK.read_bytes()))

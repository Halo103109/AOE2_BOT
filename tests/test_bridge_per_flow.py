"""Offline control-flow check of the PER pass rendered by tools.bridge_per.

A tiny interpreter walks the real rule text (parsed by tools.bridge_audit._parse)
against synthetic DUC search lists and XS callback stand-ins. It checks PER only:
jumps, local row indices, the focus SN restore, write ranges and termination.
"""
from __future__ import annotations

import operator
import unittest

from tools import bridge_per
from tools.bridge_audit import GOALS, _parse

CMP = {'==': operator.eq, '!=': operator.ne, '<': operator.lt, '<=': operator.le,
       '>': operator.gt, '>=': operator.ge}
MATH = {'=': lambda a, b: b, '+': operator.add, '-': operator.sub, '*': operator.mul}
NAMES = bridge_per.DATA + ('min-range',)
FOCUS = 'sn-focus-player'
TEXT = bridge_per.render()


def unit(uid, x=10, y=10, owner=1, alive=True):
    return {'uid': uid, 'x': x, 'y': y, 'owner': owner, 'alive': alive,
            'precise-x': x * 100 + 50, 'precise-y': y * 100 + 50}


def field(obj, name):
    alias = {'unique-id': obj['uid'], 'player': obj['owner']}
    return alias.get(name, obj.get(name, obj['uid'] * 100 + NAMES.index(name)))


class Sim:
    def __init__(self, xs, lists=None, goals=None, clock=100, me=1, target=2,
                 enemies=(2,), players=(1, 2), dark=(), limit=20000):
        rules = [r[2:] if r[1] == 'defrule' else None for r in _parse(TEXT)]
        assert all(b and '=>' in b for b in rules), 'not a (defrule facts => actions) list'
        self.rules = [(b[:b.index('=>')], b[b.index('=>') + 1:]) for b in rules]
        self.xs, self.clock, self.me, self.limit = xs, clock, me, limit
        self.enemies, self.players, self.dark = set(enemies), set(players), set(dark)
        self.queue = {k: list(v) for k, v in (lists or {}).items()}
        self.g = dict(goals or {})
        self.sn = {FOCUS: me, 'sn-target-player': target}
        self.local, self.remote, self.filters = [], [], []
        self.obj, self.precise, self.point, self.last = None, None, None, (0, 0)
        self.writes, self.calls, self.log, self.finds = set(), [], [], []
        self.selects, self.takes, self.rows, self.submits = [], [], [], []

    def get(self, slot):
        return self.g.get(int(slot), 0)

    def put(self, slot, value):
        self.writes.add(int(slot))
        self.g[int(slot)] = value

    def num(self, atom):
        return self.me if atom == 'my-player-number' else int(atom)

    def operand(self, kind, atom):
        return {'c': self.num, 'g': self.get, 's': self.sn.__getitem__}[kind](atom)

    def who(self, atom):
        assert atom == 'target', atom
        return self.sn['sn-target-player']

    def visible(self, x, y):
        return x >= 0 and y >= 0 and (x, y) not in self.dark

    def fact(self, form):
        _, head, *a = form
        if head in ('true', 'not', 'and'):
            return all([self.fact(f) for f in a]) != (head == 'not')  # (true) has no args
        if head == 'goal':
            return self.get(a[0]) == self.num(a[1])
        if head == 'up-compare-goal':
            kind, op = a[1].split(':')
            return CMP[op](self.get(a[0]), self.operand(kind, a[2]))
        if head == 'player-in-game':
            return self.who(a[0]) in self.players
        if head == 'stance-toward':
            assert a[1] == 'diplomacy_stance-enemy'
            return self.who(a[0]) in self.enemies
        if head == 'up-set-target-object':
            rows = {'search-local': self.local, 'search-remote': self.remote}[a[0]]
            idx = self.operand(a[1][0], a[2])
            self.selects.append((a[0], idx, len(rows)))
            if not 0 <= idx < len(rows) or not rows[idx]['alive']:
                return False
            self.obj = rows[idx]
            return True
        if head == 'up-point-explored':
            assert a[1:] == ['c:==', 'explored-visible']
            return self.visible(self.get(a[0]), self.get(int(a[0]) + 1))
        raise AssertionError(f'unmodelled fact {head}')

    def act(self, form):
        _, head, *a = form
        if head == 'set-goal':
            self.put(a[0], self.num(a[1]))
        elif head == 'up-modify-goal':
            kind, op = a[1].split(':')
            self.put(a[0], MATH[op](self.get(a[0]), self.operand(kind, a[2])))
        elif head == 'up-modify-sn':
            kind, op = a[1].split(':')
            assert a[0] == FOCUS and op == '=', form
            self.sn[FOCUS] = self.operand(kind, a[2])
        elif head == 'up-jump-direct':
            self.jump = int(a[1])
        elif head == 'xs-script-call':
            self.calls.append(a[0][1:-1])
            if a[0][1:-1] in self.xs:
                self.xs[a[0][1:-1]](self)
        elif head == 'up-get-fact':
            self.put(a[2], {('0', '0'): self.clock, ('resource-amount', 'amount-wood'): 500}[a[0], a[1]])
        elif head == 'up-full-reset-search':
            self.local, self.remote, self.filters = [], [], []
        elif head.startswith('up-filter-'):
            self.filters.append((head, *a))
        elif head in ('up-find-local', 'up-find-remote', 'up-find-resource'):
            todo = self.queue.get((head, a[1]))
            batch = (todo.pop(0) if todo else [])[:self.num(a[3])]
            (self.local if head == 'up-find-local' else self.remote).extend(batch)
            self.last = (len(batch), 0) if head == 'up-find-local' else (0, len(batch))
            self.finds.append((a[1], len(batch), self.sn[FOCUS], self.precise, tuple(self.filters)))
        elif head == 'up-get-search-state':
            for i, v in enumerate((len(self.local), self.last[0], len(self.remote), self.last[1])):
                self.put(int(a[0]) + i, v)
        elif head in ('up-set-precise-target-point', 'up-set-target-point'):
            setattr(self, 'precise' if 'precise' in head else 'point', (self.get(a[0]), self.get(int(a[0]) + 1)))
        elif head == 'up-get-point':
            here = (self.obj['x'], self.obj['y']) if a[0] == 'position-curr-object' else (30, 40)
            assert a[0] in ('position-curr-object', 'position-targeting-point'), a[0]
            self.put(a[1], here[0])
            self.put(int(a[1]) + 1, here[1])
        elif head == 'up-get-object-data':
            self.put(a[1], field(self.obj, a[0].removeprefix('object_data-')))
        elif head == 'up-log-data':
            self.log.append(self.get(a[3]))
        elif head != 'do-nothing':
            raise AssertionError(f'unmodelled action {head}')

    def run(self):
        start, pc, steps = bridge_per.START, bridge_per.START, 0
        while pc - start < len(self.rules):
            steps += 1
            assert steps < self.limit, f'no exit after {steps} rules, stuck near {pc}'
            facts, actions = self.rules[pc - start]
            self.jump = None
            if all([self.fact(f) for f in facts]):
                for form in actions:
                    self.act(form)
            if self.jump is not None:
                assert start <= self.jump < start + len(self.rules), self.jump
            pc = pc + 1 if self.jump is None else self.jump
        return self


# -- XS stand-ins: just enough to steer PER, no XS arithmetic -------------
def pulse(mode='ok', topic=1, kind=1):
    def fn(s):
        if mode == 'ok':
            s.g.update({12205: 1, 12204: topic, 12221: kind, 12228: 0, 12206: s.clock + 4})
        elif mode in ('pass', 'fail'):
            s.g.update({12205: 2, 12208: 4242, 12202: int(mode == 'fail')})
    return fn


def take(reject=lambda s, row: False):
    def fn(s):
        row = {k: s.g.get(k) for k in range(12901, 12925)}
        s.takes.append((s.g[12229], s.g[12216], row[12901]))
        s.rows.append((s.obj, row))
        if reject(s, row):
            return  # leave 12228 = 1: PER must stop reading
        if s.g[12229] in (0, 4):
            s.g[12218], s.g[12219] = row[12903], row[12904]
        s.g[12228] = 0
    return fn


def submit(reply=True):
    def fn(s):
        s.submits.append((s.sn[FOCUS], s.g.get(12228), s.point))
        if reply:
            s.g[12205] = 2
    return fn


def xs(topic=1, kind=1, **over):
    calls = {'abPulse': pulse('ok', topic, kind), 'abTake': take(), 'abSubmit': submit()}
    calls.update(over)
    return calls


LOC, REM, RES = 'up-find-local', 'up-find-remote', 'up-find-resource'
VILLS = [unit(1, 5, 5), unit(2, 6, 6), unit(3, 7, 7)]


def camp(crew=VILLS, nodes=([unit(50, 8, 8, 0), unit(51, 9, 9, 0)],), res='amount-wood'):
    return {(LOC, 'class-villager'): [VILLS, crew], (LOC, 'town-center'): [[unit(20, 4, 4)]],
            (LOC, 'lumber-camp'): [[unit(21, 3, 3)]], (LOC, 'mining-camp'): [[unit(22, 2, 2)]],
            (RES, res): list(nodes)}


def battle(enemy=None):
    return {(LOC, 'knight'): [[unit(30, 20, 20)]], (LOC, 'battering-ram'): [[unit(31, 21, 21)]],
            (LOC, 'galley'): [[unit(32, 22, 22)]], (LOC, 'dock'): [[unit(33, 1, 1)]],
            (LOC, 'town-center'): [[unit(20, 4, 4)]], (LOC, 'class-all-units'): [[unit(34, 19, 19)]],
            (REM, 'class-all-units'): [enemy or [unit(40, 25, 25, 2), unit(41, 26, 26, 2)]]}


class PerFlowTest(unittest.TestCase):
    def check(self, s, observed=True):
        self.assertEqual(s.sn[FOCUS], s.me, 'focus SN not restored')
        self.assertLessEqual(s.writes, set(GOALS), 'goal write outside scratch range')
        for kind, idx, size in s.selects:
            self.assertTrue(0 <= idx < size, f'{kind} row {idx} of {size}')
        for obj, row in s.rows:
            self.assertTrue(s.visible(obj['x'], obj['y']))
            self.assertEqual([row[12901 + i] for i in range(19)], [field(obj, n) for n in bridge_per.DATA])
            self.assertEqual((row[12923], row[12924]), (obj['uid'], field(obj, 'min-range')))
        if observed:
            self.assertEqual(s.calls.count('abSubmit'), 1)
            self.assertTrue(all(f == s.me for f, _, _ in s.submits), 'submit before focus restore')
            self.assertEqual(s.submits[0][2], (30, 40))
        self.assertEqual(len(s.log), int(12202 in s.writes or s.g.get(12205) == 2))

    def test_gate_skips_without_pulse(self):
        for goals in ({12206: 101}, {12201: 21000}, {12202: 1}):
            with self.subTest(goals=goals):
                s = Sim(xs(), goals=goals).run()
                self.assertEqual((s.calls, s.writes, s.log), ([], {12200}, []))

    def test_no_xs_reports_fault_and_leaves_focus(self):
        s = Sim({}, goals={12201: 6}).run()
        self.assertEqual(s.calls, ['abPulse'])
        self.assertEqual((s.g[12202], s.log), (1, [7 * 100000 + 1000 + 100 + 2]))
        self.assertEqual(s.finds, [])
        self.check(s, observed=False)

    def test_self_test_pass_and_fail_skip_observation(self):
        for mode in ('pass', 'fail'):
            with self.subTest(mode=mode):
                s = Sim({'abPulse': pulse(mode)}).run()
                self.assertEqual((s.calls, s.log, s.finds), (['abPulse'], [4242], []))
                self.assertNotIn(12202, s.writes)
                self.check(s, observed=False)

    def test_camp_lists_and_local_indices(self):
        dark = {(5, 5)}
        s = Sim(xs(), camp(), dark=dark).run()
        self.check(s)
        # Anchor stops at the first lit villager; later rows count from zero per list.
        self.assertEqual(s.takes, [(0, 1, 2), (1, 1, 2), (1, 2, 3), (2, 0, 20), (2, 1, 21),
                                   (3, 0, 50), (3, 1, 51)])
        crew = s.finds[1]
        self.assertEqual(crew[3], (650, 650))
        self.assertIn(('up-filter-distance', 'c:', '-1', 'c:', '8'), crew[4])
        self.assertNotIn('mining-camp', [f[0] for f in s.finds])
        self.assertEqual(s.submits, [(1, 0, (30, 40))])

    def test_dense_patch_retries_smaller_radius(self):
        full = [unit(60 + i, 8, 8, 0) for i in range(17)]
        s = Sim(xs(2, 3), camp(nodes=[full, full[:5]], res='amount-gold')).run()
        self.check(s)
        self.assertEqual([t[1] for t in s.takes if t[0] == 3], [0, 1, 2, 3, 4])
        self.assertEqual([f[1] for f in s.finds if f[0] == 'amount-gold'], [17, 5])
        self.assertNotIn('lumber-camp', [f[0] for f in s.finds])
        s = Sim(xs(2, 3), camp(nodes=[full, full], res='amount-gold')).run()
        self.check(s)
        self.assertEqual(([t for t in s.takes if t[0] == 3], s.submits[0][1]), ([], 1))

    def test_battle_switches_focus_and_restores(self):
        for topic, subject, home in ((3, 30, 20), (4, 31, 20), (5, 32, 33)):
            with self.subTest(topic=topic):
                s = Sim(xs(topic), battle()).run()
                self.check(s)
                self.assertEqual(s.takes, [(4, 0, subject), (7, 0, home), (5, 0, 34),
                                           (6, 0, 40), (6, 1, 41)])
                self.assertTrue(all(f[2] == 2 for f in s.finds), 'search ran under wrong focus')

    def test_target_not_enemy_or_gone(self):
        for enemies, players in (((), (1, 2)), ((2,), (1,))):
            with self.subTest(enemies=enemies, players=players):
                s = Sim(xs(3), battle(), enemies=enemies, players=players).run()
                self.check(s)
                self.assertEqual((s.finds, s.takes, s.submits[0][1]), ([], [], 1))

    def test_invalid_subject_stops_before_lists(self):
        lists = battle()
        lists[(LOC, 'knight')] = [[]]
        s = Sim(xs(3), lists).run()
        self.check(s)
        self.assertEqual((s.takes, len(s.finds)), ([], 1))
        s = Sim(xs(), camp(), dark={(5, 5), (6, 6), (7, 7)}).run()
        self.check(s)
        self.assertEqual((s.takes, len(s.finds)), ([], 1))

    def test_stale_target_stops_with_flag(self):
        crew = [VILLS[0], unit(9, 6, 6, alive=False), VILLS[2]]
        s = Sim(xs(), camp(crew)).run()
        self.check(s)
        self.assertEqual(s.takes, [(0, 0, 1), (1, 0, 1)])
        self.assertEqual((s.submits[0][1], [f[0] for f in s.finds]), (1, ['class-villager'] * 2))

    def test_duplicate_old_unit_rejected_by_xs_stops(self):
        seen = set()

        def dup(s, row):
            hit = (s.g[12229], row[12901]) in seen
            seen.add((s.g[12229], row[12901]))
            return hit
        crew = [VILLS[0], unit(1, 6, 6), VILLS[2]]
        s = Sim(xs(abTake=take(dup)), camp(crew)).run()
        self.check(s)
        self.assertEqual(s.takes, [(0, 0, 1), (1, 0, 1), (1, 1, 1)])
        self.assertEqual(s.submits[0][1], 1)

    def test_invisible_rows_skipped_but_flow_continues(self):
        s = Sim(xs(), camp(), dark={(6, 6), (7, 7)}).run()
        self.check(s)
        self.assertEqual([t[:2] for t in s.takes if t[0] == 1], [(1, 0)])
        self.assertEqual([t[0] for t in s.takes].count(3), 2)

    def test_full_list_never_read(self):
        many = [unit(100 + i, 5, 5) for i in range(40)]
        s = Sim(xs(), camp(many)).run()
        self.check(s)
        self.assertEqual((s.takes, s.submits[0][1]), ([(0, 0, 1)], 1))
        s = Sim(xs(3), battle(enemy=[unit(200 + i, 25, 25, 2) for i in range(40)])).run()
        self.check(s)
        self.assertEqual(([t for t in s.takes if t[0] == 6], s.submits[0][1]), ([], 1))

    def test_missing_take_or_submit_reply_fails_closed(self):
        s = Sim(xs(abTake=lambda s: None), camp()).run()
        self.check(s)
        self.assertEqual((s.submits[0][1], len(s.finds)), (1, 1))
        s = Sim(xs(abSubmit=submit(reply=False)), camp()).run()
        self.check(s)
        self.assertEqual((s.g[12202], s.log), (1, [100000 + 1000 + 100 + 2]))


if __name__ == '__main__':
    unittest.main()

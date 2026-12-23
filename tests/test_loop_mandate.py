"""Standing production mandates. Synthetic scenes only, never training examples."""
from collections import Counter
from dataclasses import replace
import unittest

from loop_cases import SIM, micro
from training.loop.actions import ACTIONS, COMBINED, Menu, extra_names, fixed
from training.loop.protocol import digest
from training.loop.runner import Binding

SCREENS, SCOUTS = 'skirmisher_full', 'scout_full'
EXTRAS = {'combined': True}


class Refill:
    """Archers into every empty range and villagers from the town center."""
    def __call__(self, view):
        from sim.model import Order
        item = dict(range='archer', town_center='villager')
        return tuple(Order(u.id, 'train', item=item[u.kind]) for u in view.own
                     if u.kind in item and u.finished and not u.queue)


class Stack:
    """Keeps asking for archers even while the ranges are busy."""
    def __call__(self, view):
        from sim.model import Order
        return tuple(Order(u.id, 'train', item='archer') for u in view.own if u.kind == 'range')


KEYS = {digest(c.__name__): c for c in (Refill, Stack)}
REFILL, STACK = KEYS


def scene(stock=(9000,)*4, *, stable=False, limit=120, foes=6, foe='skirmisher'):
    units = [dict(owner=1, kind='town_center', pos=[6, 6]), dict(owner=1, kind='range', pos=[11.5, 6.5]),
             dict(owner=1, kind='range', pos=[15.5, 6.5]), dict(owner=1, kind='villager', pos=[20.5, 20.5]),
             dict(owner=1, kind='farm', pos=[21, 13])]
    units += [dict(owner=1, kind='house', pos=[4+3*i, 25]) for i in range(5)]
    if stable:
        units.append(dict(owner=1, kind='stable', pos=[11.5, 12.5]))
    units += [dict(owner=2, kind=foe, pos=[22.5+i % 3, 22.5+i//3]) for i in range(foes)]
    return dict(schema='sim.scenario.v1', hz=2, limit_s=limit, map=['.'*48 for _ in range(30)],
                slots=[dict(id=1, stock=list(stock), age=2), dict(id=2, age=2)],
                units=[dict(u, label=f'u{i}') for i, u in enumerate(units)])


def start(config=None, bottom=REFILL, period=15, **options):
    subject = dict(dict(kind='base', bottom=bottom, scope='period'), **options)
    return micro(config or scene(), subject=subject, bindings=bindings(), period=period)


def bindings():
    return {k: Binding(k, c) for k, c in KEYS.items()}


def menu(run, view=None, orders=None, **options):
    view = run.session.observe(1) if view is None else view
    orders = Refill()(view) if orders is None else orders
    return Menu(view, run.rules, orders, **dict(dict(scope='period'), **options))


def names(m):
    return {m.labels[i][0] for i in m.options}


def option(m, name):
    return m.options[m.resolve((name, 'base'))]


def lines(option):
    return sorted(o.item for o in option.orders if o.item != 'villager')


def drive(run, name, beats=None):
    """Ask for one label at every decision. Fall back to base only when it is masked."""
    picks = []
    while not run.session.done and beats != 0:
        forced = {}
        if run.session.tick >= run.next_tick[1]:
            index = run.preview(1)['mask']
            slot = (ACTIONS+extra_names(run.players[1].get('extras'))).index((name, 'base'))
            forced = {1: slot if index[slot] else 0}
            picks.append(index[slot])
        run.step(forced)
        beats = None if beats is None else beats-1
    return picks


def paid(run):
    return Counter(j['item'] for j in run.ledger.jobs if j['owner'] == 1 and j['paid'] is not None)


@SIM
class MandateTest(unittest.TestCase):
    def clean(self, run):
        """Nothing refused, cancelled or taken from the villager production of the base."""
        jobs = [j for j in run.ledger.jobs if j['owner'] == 1]
        self.assertTrue(all(j['accepted'] and j['cancelled'] is None for j in jobs))
        self.assertGreater(paid(run)['villager'], 1)
        self.assertFalse(any(o['item'] == 'villager' for r in run.ledger.rows for o in r['overridden']))

    def test_sustained_switch(self):
        run = start()
        picks = drive(run, SCREENS)
        self.assertTrue(all(picks))
        self.assertEqual(paid(run)['archer'], 0)
        # 22 s per unit and a 3 s beat: at least five starts per range in 120 s.
        self.assertGreaterEqual(paid(run)['skirmisher'], 10)
        self.clean(run)
        waits = [d['waiting'] for d in run.decisions if d['seat'] == 1]
        self.assertIn(True, waits)
        self.assertFalse(waits[0])

    def test_waiting_has_no_order_and_keeps_paid_queue(self):
        run = start()
        run.step()
        view = run.session.observe(1)
        self.assertEqual([u.queue for u in view.own if u.kind == 'range'], [('archer',)]*2)
        m = menu(run, view)
        self.assertEqual(names(m), {'base', 'bank', 'archer_full', SCREENS, 'mix_full'})
        for name in ('archer_full', SCREENS, 'mix_full'):
            opt = option(m, name)
            self.assertTrue(opt.waiting)
            self.assertEqual((opt.orders, opt.issued), (option(m, 'bank').orders, ()))
        self.assertFalse(option(m, 'base').waiting or option(m, 'bank').waiting)
        self.assertEqual({option(m, n).index for n in names(m)}, set(m.options))
        # New stacked requests are suppressed, the paid archers still finish.
        run = start(bottom=STACK)
        run.step()
        drive(run, SCREENS)
        jobs = [j for j in run.ledger.jobs if j['owner'] == 1 and j['item'] == 'archer']
        self.assertTrue(jobs and all(j['completed'] is not None for j in jobs if j['tick'] == 0))
        self.assertTrue(all(j['cancelled'] is None for j in jobs))

    def test_order_scope_and_single_orders_unchanged(self):
        run = start()
        idle = menu(run, scope='order')
        self.assertFalse(any(o.waiting for o in idle.options.values()))
        run.step()
        view = run.session.observe(1)
        self.assertEqual(names(menu(run, view, scope='order')), {'base'})
        busy = menu(run, view)
        self.assertFalse(names(busy) & {'archer', 'skirmisher', 'scout', 'mix'})
        self.assertEqual(busy.reasons[ACTIONS.index(('skirmisher', 'base'))], 'no-idle-producer')
        # One single order spends its quota, then defers for the window.
        run = start()
        single = ACTIONS.index(('skirmisher', 'base'))
        run.step({1: single})
        while run.session.tick < run.next_tick[1]:
            run.step()
        self.assertEqual({k: n for k, n in paid(run).items() if k != 'villager'}, {'skirmisher': 1})

    def test_requirements_are_rechecked(self):
        run = start()
        run.step()
        view = run.session.observe(1)
        self.assertIn(SCREENS, names(menu(run, view)))
        self.assertNotIn(SCOUTS, names(menu(run, view)))
        ranges = {u.id for u in view.own if u.kind == 'range'}
        for changed in (replace(view, disabled=('skirmisher',)), replace(view, age=1),
                        replace(view, own=tuple(u for u in view.own if u.id not in ranges)),
                        replace(view, own=tuple(replace(u, finished=False) if u.id in ranges else u
                                                for u in view.own))):
            self.assertNotIn(SCREENS, names(menu(run, changed)))
        # An idle but unaffordable line is a refusal, not a wait.
        first = start().session.observe(1)
        for changed, options, reason in (
                (replace(first, stock=(0,)*4), {}, 'resources-or-escrow'),
                (first, dict(reserve=(9000, 0, 0, 0)), 'resources-or-escrow'),
                (replace(first, limit=first.pop), {}, 'population')):
            m = menu(run, changed, (), **options)
            self.assertEqual(m.reasons[ACTIONS.index((SCREENS, 'base'))], reason)

    def test_short_stock_in_window_then_recovery(self):
        # Food for two villagers and two screens: the wait must not overspend.
        run = start(scene((150, 70, 9000, 0)))
        drive(run, SCREENS, beats=12)
        self.assertEqual(paid(run)['skirmisher'], 2)
        self.assertEqual(paid(run)['archer'], 0)
        self.assertTrue(all(j['accepted'] for j in run.ledger.jobs if j['item'] == 'skirmisher'))
        # Same lease, stock returns between two decisions: the next beat pays.
        run = start(scene((50, 70, 9000, 0)))
        run.step()
        view = run.session.observe(1)
        run.leases[1] = ('test', ACTIONS.index((SCREENS, 'base')), None)
        empty = tuple(replace(u, queue=()) if u.kind == 'range' else u for u in view.own)
        for stock, count in (((0, 0, 0, 0), 0), ((25, 35, 0, 0), 1), ((50, 70, 0, 0), 2)):
            now = replace(view, own=empty, stock=stock)
            plan, (_, _, trace) = run._between(1, now, Stack()(now))
            self.assertEqual([o.item for o in plan], ['skirmisher']*count)
            self.assertFalse(trace['waiting'])
        run.players[1]['reserve'] = (0, 1, 0, 0)
        self.assertEqual(run._between(1, now, Stack()(now))[0][1:], ())
        self.assertTrue(run._between(1, view, ())[1][2]['waiting'])

    def test_combined_slot_is_opt_in_and_last(self):
        self.assertEqual(len(ACTIONS), 40)
        self.assertEqual(extra_names({'combined': False}), ())
        labels = extra_names(dict(combined=True, train=['villager'], research=['crossbows']))
        self.assertEqual(labels[-1], (COMBINED, 'base'))
        self.assertEqual(len(labels), 3)
        for bad in (1, 'yes', None):
            with self.assertRaises(ValueError):
                extra_names({'combined': bad})
        run = start(scene(stable=True))
        plain, more = menu(run), menu(run, extras=EXTRAS)
        self.assertEqual(more.labels[:40], ACTIONS)
        self.assertEqual({i: o for i, o in more.options.items() if i < 40}, plain.options)
        self.assertEqual(menu(run, scope='order', extras=EXTRAS).reasons[40], 'period-only')
        # Without a stable it would only duplicate the screen option.
        self.assertEqual(menu(start(), extras=EXTRAS).reasons[40], 'unavailable')
        # A label that merely ends in _full is still an ordinary extra.
        self.assertFalse(menu(run, extras={'train': ['odd_full']}).mask[40])

    def test_combined_orders_and_teacher(self):
        run = start(scene(stable=True), extras=EXTRAS)
        m = menu(run, extras=EXTRAS)
        opt = option(m, COMBINED)
        self.assertEqual(lines(opt), ['scout', 'skirmisher', 'skirmisher'])
        self.assertEqual(len({o.actor for o in opt.orders}), len(opt.orders))
        self.assertEqual(m.mandate(40), COMBINED)
        view = run.session.observe(1)
        self.assertEqual(fixed(view, m), 40)
        self.assertEqual(menu(run).labels[fixed(view, menu(run))][0], SCOUTS)
        self.assertNotEqual(fixed(view, m, ['archer_full']), 40)
        for config in (scene(stable=True, foes=2), scene(stable=True, foe='spearman')):
            other = start(config, extras=EXTRAS)
            self.assertNotEqual(fixed(other.session.observe(1), menu(other, extras=EXTRAS)), 40)
        # Scouts have first claim on food, the total stays inside the budget.
        for food, expected in ((79, ['skirmisher']*2), (80, ['scout']), (105, ['scout', 'skirmisher'])):
            m = menu(run, replace(view, stock=(food, 9000, 0, 0)), (), extras=EXTRAS)
            self.assertEqual(lines(option(m, COMBINED)), expected)

    def test_combined_continues_between_decisions(self):
        # Scouts take 30 s. A 60 s window needs both lines renewed inside it.
        run = start(scene(stable=True), period=60, extras=EXTRAS)
        picks = drive(run, COMBINED)
        self.assertTrue(all(picks))
        self.assertEqual(paid(run)['archer'], 0)
        self.assertGreaterEqual(paid(run)['scout'], 3)
        self.assertGreaterEqual(paid(run)['skirmisher'], 8)
        self.clean(run)
        inside = [o['item'] for r in run.ledger.rows if r['permission'] == 'period' for o in r['issued']]
        self.assertTrue({'scout', 'skirmisher'} <= set(inside))

    def test_restore_while_waiting(self):
        for name, options in ((SCREENS, {}), (COMBINED, dict(extras=EXTRAS))):
            run = start(scene(stable=True), **options)
            drive(run, name, beats=7)
            self.assertTrue(run.decisions[-1]['waiting'])
            other = type(run).restore(run.snapshot(), bindings())
            for r in (run, other):
                drive(r, name)
            self.assertEqual(run.snapshot(), other.snapshot())
            self.assertEqual(run.ledger.jobs, other.ledger.jobs)

    def test_renewal_price_is_reserved(self):
        from sim.model import Order
        run = start()
        view = run.session.observe(1)
        worker = next(u.id for u in view.own if u.kind == 'villager')
        farm = next(u.id for u in view.own if u.kind == 'farm')
        house = next(u.id for u in view.own if u.kind == 'house')
        renew = (Order(worker, 'renew', farm),)
        price = run.rules.profile(view.civ, view.techs)[0]['farm'].cost
        screen = run.rules.types['skirmisher'].cost
        need = tuple(a+b for a, b in zip(price, screen, strict=True))
        m = menu(run, replace(view, stock=need), renew)
        self.assertEqual(option(m, SCREENS).orders[0], renew[0])
        self.assertEqual(lines(option(m, SCREENS)), ['', 'skirmisher'])
        for i, value in enumerate(need):
            if value:
                short = tuple(v-(i == k) for k, v in enumerate(need))
                self.assertNotIn(SCREENS, names(menu(run, replace(view, stock=short), renew)))
        # A site without a renewable price, and the order scope, stay blocked.
        for orders, scope in (((Order(worker, 'renew', house),), 'period'), (renew, 'order')):
            m = menu(run, view, orders, scope=scope)
            self.assertEqual(m.reasons[ACTIONS.index((SCREENS, 'base'))], 'unknown-reservation')


if __name__ == '__main__':
    unittest.main()

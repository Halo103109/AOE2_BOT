"""Live siege reservation and escorts. Tick 0 views and pure functions, no game is played here."""
from contextlib import redirect_stderr
from copy import deepcopy
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from shutil import copyfile, copytree, ignore_patterns
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from loop_cases import SIM, declared
import siege_cases as cases
from siege_cases import ARCHER, EXTRA, FULL, RAM, SCOUTS, SECOND, STOCK, proposal, second, start
from training.loop import memory, siege
from training.loop.actions import ACTIONS, Menu
from training.loop.pool import Pool, entry
from training.loop.protocol import digest
from training.loop.representation import TABLES
from training.loop.siege import Hold, Stack

course = cases.course_tool()
ESCROW = 'resources-or-escrow'
RESERVED = [TABLES['context'].columns.index(k) for k in TABLES['context'].columns if k.startswith('reserved_')]


def own(view, kind):
    return next(u for u in view.own if u.kind == kind)


def edit(view, kind, **changes):
    return replace(view, own=tuple(replace(u, **changes) if u.kind == kind else u for u in view.own))


@SIM
class ReservationTests(unittest.TestCase):
    def test_reported_leak_and_its_refusal(self):
        for seat in (1, 2):
            for reverse in (False, True):
                with self.subTest(seat=seat, reverse=reverse):
                    old, _ = start('old', seat=seat, reverse=reverse)
                    seen = old.preview(seat)
                    self.assertEqual((seen['suggested'], old.session.observe(seat).stock), (FULL, STOCK))
                    self.assertEqual([o['item'] for o in seen['orders'][FULL] if o['verb'] == 'train'], ['archer'])
                    run, _ = start('hold', seat=seat, reverse=reverse)
                    menu, note, orders = proposal(run, seat)
                    self.assertEqual(note['hold'], Hold('held', 'ram', '', RAM))
                    self.assertFalse([o for o in orders if o.verb in ('train', 'research', 'build')])
                    self.assertEqual(run.preview(seat)['suggested'], 0)
                    for name in ('archer', 'archer_full', 'skirmisher', 'skirmisher_full', 'mix_full'):
                        self.assertEqual(menu.reasons[ACTIONS.index((name, 'base'))], ESCROW)

    def test_audit_keeps_the_old_menu_and_names_the_breach(self):
        old, _, _ = proposal(start('old')[0])
        run, _ = start('audit')
        menu, note, _ = proposal(run)
        self.assertEqual((menu.options, menu.reasons, menu.mask), (old.options, old.reasons, old.mask))
        self.assertIn(FULL, menu.breaches)
        self.assertNotIn(0, menu.breaches)
        row = siege.trace(run.players[1]['siege'], note, breaches=menu.breaches, action=FULL)
        self.assertEqual((row['replanned'], row['status'], row['cost']), (True, 'held', list(RAM)))
        self.assertFalse(siege.trace(run.players[1]['siege'], note, breaches=menu.breaches, action=0)['replanned'])
        self.assertEqual(json.loads(json.dumps(row)), row)
        self.assertEqual(old.breaches, frozenset())

    def test_policy_sees_the_amount_the_menu_uses(self):
        self.assertEqual(len(RESERVED), 4)
        def shown(mode, **options):
            values = start(mode, **options)[0].preview(1)['state']['tables']['context'][0][0]
            return [values[i] for i in RESERVED]
        self.assertEqual(shown('old'), [0]*4)
        self.assertEqual(shown('hold'), shown('audit'))
        self.assertEqual([v > 0 for v in shown('hold')], [False, True, True, False])
        self.assertEqual(shown('hold', reserve=False), [0]*4)

    def test_unrelated_stock_stays_usable(self):
        run, _ = start('hold', stable=True)
        menu, note, _ = proposal(run)
        self.assertEqual(note['hold'].status, 'held')
        self.assertEqual([o.item for o in menu.options[SCOUTS].orders if o.verb == 'train'], ['scout'])
        self.assertEqual(menu.reasons[FULL], ESCROW)
        # Stock beyond the reservation is free too. An unfinished workshop keeps the ram waiting.
        for stock, legal in ((tuple(a+b for a, b in zip(RAM, ARCHER)), True), ((0, 184, 120, 0), False),
                             ((0, 185, 119, 0), False)):
            view = replace(edit(run.session.observe(1), 'workshop', finished=False), stock=stock)
            menu, note, orders = proposal(run, view=view)
            self.assertEqual((note['hold'].status, note['hold'].cost), ('held', RAM))
            spent = [o for o in orders if o.verb in ('build', 'research', 'train')]
            self.assertEqual((spent, menu.mask[FULL]), ([], legal), stock)

    def test_reservation_ends_when_the_bottom_releases_it(self):
        run, _ = start('hold')
        view = run.session.observe(1)
        rich = replace(view, stock=(0, 185, 120, 0))
        menu, note, orders = proposal(run, view=rich)
        self.assertEqual((note['hold'].status, note['hold'].cost), ('ordered', siege.FREE))
        self.assertIn('ram', [o.item for o in orders])
        self.assertTrue(menu.mask[FULL])  # the ram is paid in full before the archer
        self.assertIn('ram', [o.item for o in menu.options[FULL].orders])
        paid = edit(view, 'workshop', queue=('ram',))
        for other in (paid, replace(view, visible=(), memory=())):
            menu, note, _ = proposal(run, view=other)
            self.assertEqual(note['hold'], Hold('none'))
            self.assertTrue(menu.mask[FULL])
        menu, note, _ = proposal(start('hold', reserve=False)[0])
        self.assertEqual((note['hold'], menu.mask[FULL]), (Hold('off'), True))

    def test_missing_workshop_is_part_of_the_reservation(self):
        run, _ = start('hold', workshop=False)
        price = run.rules.types['workshop'].cost
        _, note, _ = proposal(run)
        self.assertEqual(note['hold'], Hold('held', 'ram', 'workshop', tuple(a+b for a, b in zip(RAM, price))))

    def test_reserved_unit_itself_is_an_authorized_plan(self):
        run, _ = start('hold')
        view = replace(run.session.observe(1), stock=RAM)
        extras = dict(train=['ram', 'spearman'])
        hold = Hold('held', 'ram', '', RAM)
        menu = Menu(view, run.rules, (), extras=extras, scope='period', hold=hold)
        self.assertEqual((menu.mask[40], menu.reasons[41], menu.breaches), (True, ESCROW, frozenset()))

    def test_refill_uses_the_reservation_of_its_own_beat(self):
        """The mandate was bought earlier. Every later beat reads the reservation again."""
        for mode, items in (('hold', []), ('audit', ['archer'])):
            run, _ = start(mode)
            view = run.session.observe(1)
            run.leases[1] = ('earlier', FULL, None)
            _, note, orders = proposal(run)
            plan, (_, _, trace) = run._between(1, view, orders, note)
            self.assertEqual([o.item for o in plan if o.verb == 'train'], items)
            self.assertEqual((trace['permission'], trace['siege']['replanned']), ('period', bool(items)))
            view = edit(view, 'workshop', queue=('ram',))
            _, note, orders = proposal(run, view=view)
            plan, _ = run._between(1, view, orders, note)
            self.assertEqual([o.item for o in plan if o.verb == 'train'], ['archer'])
        run, _ = start('old')
        run.leases[1] = ('earlier', FULL, None)
        self.assertNotIn('siege', run._between(1, run.session.observe(1), ())[1][2])

    def test_reservation_is_read_not_guessed(self):
        run, _ = start('hold')
        view, governor = run.session.observe(1), run.agents[1][0].governor
        with self.assertRaisesRegex(ValueError, 'repeat its own decision'):
            siege.held(governor, view, ())
        # Nothing another seat hides can matter: only the View goes in.
        self.assertEqual(siege.held(governor, view, governor(view)).cost, RAM)


@SIM
class OptionTests(unittest.TestCase):
    def test_versions_and_unsupported_bottoms(self):
        self.assertIsNone(siege.settings(None))
        good = siege.plan('hold', 4)
        paced = siege.plan('hold', 4, 'threat')
        self.assertEqual((set(paced)-set(good), siege.settings(paced)), ({'pace'}, paced))
        for bad in ({}, dict(good, schema='ab.loop.siege.v2'), dict(good, pace='threat'), dict(paced, escorts=0),
                    dict(paced, pace='count'), dict(good, escrow='free'), dict(good, escorts=True),
                    dict(good, escorts=-1), dict(good, extra=1), 'hold'):
            with self.assertRaises(ValueError):
                siege.settings(bad)
        for change in (dict(siege=None), dict(siege=dict(good, schema='x')), dict(siege=good, bottom='0'*64)):
            with self.assertRaises(ValueError):
                Pool({'a': entry('a', 'visible-rule', **change)})
        class Other(type(start()[0].agents[1][0])):
            pass
        for bottom in (None, Other.__new__(Other)):
            with self.assertRaisesRegex(ValueError, 'plain public Governor'):
                Stack(bottom, good)

    def test_only_the_reservation_can_be_promoted(self):
        for escrow in siege.ESCROW:
            self.assertFalse(siege.experimental(siege.plan(escrow)))
            self.assertTrue(siege.experimental(siege.plan(escrow, 1)))
            self.assertTrue(siege.experimental(siege.plan(escrow, 4, 'threat')))
        self.assertFalse(siege.experimental(None))
        from sim.rules import Rules
        from training.loop.study import Study, load_plan
        sources = dict(rules=Rules.load().export(), book=course.book(course.load()))
        for name, expected in (('siege-hold-v1', False), ('siege-push-v1', True)):
            plan = load_plan(Path(course.COURSE).parent/f'{name}.json')
            study = Study(declared(plan, sources['book']), **sources)
            self.assertEqual(study.describe()['experimental'], expected)

    def test_default_controllers_are_untouched(self):
        from sim.settlement import Governor
        run, _ = start('old')
        self.assertTrue(all(type(a) is Governor for a, _ in run.agents.values()))
        self.assertEqual(run._header()['players']['1'], dict(kind='fixed', scope='period'))
        run, _ = start('hold')
        self.assertEqual([type(run.agents[k][0]) for k in (1, 2)], [Stack, Governor])

    def test_memory_is_verified_and_forked(self):
        run, _ = start('push')
        base = run.agents[1][0]
        view, ram = scene(run)
        before = memory.controller(base)
        other = deepcopy(base)
        other.propose(view)
        self.assertNotEqual(memory.controller(other), before)
        self.assertEqual(memory.controller(base), before)
        again = deepcopy(base)
        self.assertEqual(again.propose(view), deepcopy(base).propose(view))
        self.assertEqual(memory.controller(again), memory.controller(other))

    def test_study_and_controls_share_the_plan(self):
        from sim.rules import Rules
        from training.loop.study import Study, load_plan
        folder = Path(course.COURSE).parent
        sources = dict(rules=Rules.load().export(), book=course.book(course.load()))
        plan = declared(load_plan(folder/'siege-push-v1.json'), sources['book'])
        study = Study(plan, **sources)
        for name in ('base', 'rule'):
            self.assertEqual(study.entries[name]['controller']['siege'], plan['settings']['siege'])
        self.assertNotIn('siege', study.entries['pressure']['controller'])
        plan['settings']['siege']['schema'] = 'ab.loop.siege.v0'
        with self.assertRaisesRegex(ValueError, 'version'):
            Study(plan, **sources)
        self.assertNotIn('siege', Study(declared(load_plan())).authority)


def scene(run, soldiers=2, *, foe=None, near=0.):
    """A ram on its way to the visible barracks with soldiers beside it. Only a View, never a World."""
    from sim.model import Contact, Order, Own
    view = run.session.observe(1)
    site = next(c for c in view.visible if c.kind == 'barracks')
    def unit(uid, kind, pos):
        return Own(uid, kind, pos, float(run.rules.types[kind].hp), Order(uid, 'idle'), 0, 0, 0, True, (), 0, '')
    ram = unit(900, 'ram', (site.pos[0]-14, site.pos[1]))
    crew = tuple(unit(901+i, 'knight', (ram.pos[0]-1-near, ram.pos[1]+i)) for i in range(soldiers))
    extra = () if foe is None else (Contact(800, 2, 'knight', foe(ram.pos), 100., 0, True),)
    return replace(view, own=view.own+(ram, *crew), visible=view.visible+extra), ram


@SIM
class EscortTests(unittest.TestCase):
    def orders(self, **options):
        run, _ = start('push')
        view, ram = scene(run, **options)
        base = deepcopy(run.agents[1][0])
        orders, note = base.propose(view)
        self.assertEqual(len({o.actor for o in orders}), len(orders))
        return {o.actor: o for o in orders}, note, view, ram

    def test_escorts_walk_with_the_ram_to_a_known_producer(self):
        got, note, view, ram = self.orders()
        goal = next(c for c in view.visible if c.kind == 'barracks')
        self.assertEqual(note['escorts'], (901, 902))
        self.assertEqual({got[k].verb for k in (901, 902)}, {'assault'})
        self.assertEqual({got[k].point for k in (901, 902)}, {goal.pos})
        self.assertIn(got[900].verb, ('attack', 'move'))
        # Behind the leash they return to the ram, ahead of it they wait.
        got, _, _, ram = self.orders(near=6.)
        self.assertEqual({got[k].point for k in (901, 902)}, {ram.pos})
        got, *_ = self.orders(near=-9.)
        self.assertEqual({got[k].verb for k in (901, 902)}, {'guard'})

    def test_escorts_fight_what_threatens_the_ram(self):
        got, _, _, _ = self.orders(foe=lambda p: (p[0]+4, p[1]))
        self.assertEqual({(got[k].verb, got[k].target) for k in (901, 902)}, {('attack', 800)})

    def test_too_few_soldiers_or_a_raid_leave_the_army_to_the_bottom(self):
        self.assertEqual(self.orders(soldiers=1)[1]['escorts'], ())
        run, _ = start('push')
        home = own(run.session.observe(1), 'town_center').pos
        self.assertEqual(self.orders(foe=lambda _: (home[0]-6, home[1]))[1]['escorts'], ())

    def test_further_rams_wait_for_soldiers_but_never_the_first(self):
        from sim.model import Order
        run, _ = start('push')
        base = run.agents[1][0]
        view = run.session.observe(1)
        shop = own(view, 'workshop')
        order = (Order(shop.id, 'train', item='ram'), Order(own(view, 'town_center').id, 'train', item='villager'))
        def pace(view):
            return base._pace(base._gate(view), order)
        self.assertEqual(pace(view), (order, ()))
        for soldiers, kept in ((1, order[1:]), (2, order)):
            more, _ = scene(run, soldiers)
            self.assertEqual(pace(more), (kept, order[:len(order)-len(kept)]))
        # Without any building that could train an escort, waiting would never end.
        alone = replace(scene(run, 0)[0], own=tuple(u for u in scene(run, 0)[0].own
                                                    if u.kind not in ('barracks', 'range')))
        self.assertEqual(pace(alone), (order, ()))


def trains(orders, item='ram'):
    return sum(o.verb == 'train' and o.item == item for o in orders)


def enemies(view, count, first=700):
    from sim.model import Contact
    spot = own(view, 'town_center').pos
    return replace(view, visible=view.visible+tuple(
        Contact(first+i, 2, 'knight', (spot[0]+20, spot[1]+i), 100., view.tick, True) for i in range(count)))


@SIM
class PaceTests(unittest.TestCase):
    """One ram quota for the bottom, the extra actions, the refills and the trace."""
    def test_reported_second_ram_is_refused_on_every_seat_and_mirror(self):
        for seat in (1, 2):
            for reverse in (False, True):
                with self.subTest(seat=seat, reverse=reverse):
                    run, _ = second('strict', seat=seat, reverse=reverse)
                    menu, note, orders = proposal(run, seat)
                    self.assertEqual((trains(note['deferred']), trains(orders)), (1, 0))
                    self.assertEqual((note['gate'].status, note['gate'].quota, note['gate'].fielded), ('closed', 0, 1))
                    self.assertEqual((menu.mask[EXTRA], menu.reasons[EXTRA]), (False, 'siege-pace'))
                    self.assertFalse(any(trains(opt.orders) for opt in menu.options.values()))
                    self.assertNotIn(EXTRA, run.preview(seat)['orders'])
                    with self.assertRaisesRegex(ValueError, 'illegal intervention'):
                        run.step({seat: EXTRA})
                    self.assertEqual(run.session.tick, 0)

    def test_the_bottom_orders_no_soldier_instead(self):
        """Why the count can wait for ever: the Governor spent its one army order on the dropped ram."""
        run, _ = second('strict')
        _, note, orders = proposal(run)
        self.assertEqual((len(note['deferred']), [o for o in orders if o.verb == 'train']), (1, []))

    def test_legitimate_rams_stay_available(self):
        for name, mode, options in (('no plan', 'old', {}), ('no escorts asked', 'hold', {}),
                                    ('escorts there', 'strict', dict(knights=4)), ('explicit audit', 'free', {})):
            with self.subTest(name):
                menu, _, orders = proposal(second(mode, **options)[0])
                # The bottom may order that ram itself. Then its only workshop is taken.
                self.assertTrue(menu.mask[EXTRA] or trains(orders), menu.reasons)
        # The first ram, and a purchase that has nothing to do with rams.
        run, _ = start('strict', game=SECOND, extras=dict(train=['ram']))
        menu, note, orders = proposal(run)
        self.assertEqual((note['gate'].status, note['deferred']), ('first', ()))
        self.assertTrue(menu.mask[EXTRA] or trains(orders))
        run, _ = second('strict', extras=('ram', 'archer', 'spearman'), )
        menu, _, _ = proposal(run)
        self.assertEqual([menu.reasons.get(EXTRA+i) for i in range(3)], ['siege-pace', None, ESCROW])

    def test_escorts_there_but_stock_missing(self):
        run, _ = second('strict', knights=4)
        view = run.session.observe(1)
        menu, _, _ = proposal(run, view=replace(view, stock=(0, 259, 75, 0)))
        self.assertEqual(menu.reasons[EXTRA], ESCROW)
        menu, _, orders = proposal(run, view=view)
        self.assertTrue(menu.mask[EXTRA] or trains(orders))

    def test_audit_admits_the_changed_plan(self):
        run, _ = second('free')
        menu, note, _ = proposal(run)
        self.assertEqual((trains(note['deferred']), menu.hurried), (1, {EXTRA}))
        self.assertIn(EXTRA, menu.breaches)
        plan = run.players[1]['siege']
        def row(action):
            return siege.trace(plan, note, breaches=menu.breaches, hurried=menu.hurried, action=action)
        self.assertEqual((row(EXTRA)['replanned'], row(0)['replanned']), (True, False))
        self.assertEqual((row(EXTRA)['pace']['breaches'], row(EXTRA)['pace']['status']), ([EXTRA], 'closed'))
        self.assertEqual(json.loads(json.dumps(row(EXTRA))), row(EXTRA))

    def test_two_workshops_cannot_split_the_quota(self):
        """The bottom's first ram counts before the menu offers another one."""
        run, _ = start('strict', game=SECOND, extras=dict(train=['ram']))
        view = run.session.observe(1)
        shop = own(view, 'workshop')
        view = replace(view, stock=(0, 420, 150, 0), own=view.own+(replace(shop, id=950, pos=(shop.pos[0], 30.5)),))
        menu, note, orders = proposal(run, view=view)
        self.assertEqual((trains(orders), note['gate'].quota, menu.reasons[EXTRA]), (1, 1, 'siege-pace'))
        # A paid ram counts as well, and nothing touches its queue.
        paid = replace(view, own=tuple(replace(u, queue=('ram',)) if u.id == shop.id else u for u in view.own))
        menu, note, orders = proposal(run, view=paid)
        self.assertEqual((note['gate'].queued, menu.reasons[EXTRA], trains(orders)), (1, 'siege-pace', 0))
        self.assertFalse([o for o in orders if o.verb.startswith('cancel')])

    def test_refill_beats_follow_the_same_quota(self):
        for lease in (0, FULL, EXTRA):
            run, _ = second('strict')
            view = run.session.observe(1)
            run.leases[1] = ('earlier', lease, None)
            _, note, orders = proposal(run)
            plan, (_, _, trace) = run._between(1, view, orders, note)
            self.assertEqual((trains(plan), len(trace['siege']['deferred'])), (0, 1))
            self.assertEqual((trace['siege']['pace']['status'], trace['siege']['replanned']), ('closed', False))

    def test_threat_waits_only_while_outnumbered(self):
        run, _ = second('threat')
        view = run.session.observe(1)
        menu, note, orders = proposal(run, view=view)
        self.assertEqual((note['gate'].status, note['deferred'], trains(orders)), ('clear', (), 1))
        menu, note, orders = proposal(run, view=enemies(view, 1))
        self.assertEqual((note['gate'].status, trains(orders), menu.reasons[EXTRA]), ('closed', 0, 'siege-pace'))
        matched, _ = second('threat', knights=2)
        for count, status in ((2, 'clear'), (3, 'closed')):
            _, note, _ = proposal(matched, view=enemies(matched.session.observe(1), count))
            self.assertEqual((note['gate'].status, note['gate'].soldiers), (status, 2))

    def test_the_wait_is_bounded_and_buys_one_ram(self):
        run, _ = second('threat')
        base, view = run.agents[1][0], enemies(run.session.observe(1), 5)
        def at(seconds, **changes):
            return base._gate(replace(view, tick=round(seconds*view.hz), **changes))
        poor = at(0, stock=(0, 0, 0, 0))
        self.assertEqual((poor.status, poor.until), ('closed', None))
        end = at(1).until/view.hz-1
        # Four soldiers from a range and a barracks: two rounds of the slower building.
        types = run.rules.types
        self.assertEqual(end, 2*max(types['spearman'].seconds, min(types[k].seconds for k in ('archer', 'skirmisher'))))
        self.assertEqual(at(end).quota, 0)
        # Losing sight of the enemy opens the gate, and does not start the wait again.
        self.assertEqual(at(end, visible=()).status, 'clear')
        self.assertEqual((at(end).until/view.hz, at(end+1).status, at(end+1).quota), (end+1, 'expired', 1))
        before = memory.controller(base)
        self.assertEqual(memory.controller(deepcopy(base)), before)
        # The ram is paid: the next one waits for its own time.
        busy = tuple(replace(u, queue=('ram',)) if u.kind == 'workshop' else u for u in view.own)
        self.assertEqual((at(end+4, own=busy).status, at(end+4, own=busy).until), ('closed', None))
        self.assertNotEqual(memory.controller(base), before)
        self.assertGreater(at(end+40).until, (end+40)*view.hz)


def shops(view, queues, *, rams=0, gone=()):
    """The same View with these workshops: id -> paid queue. Further rams get new ids."""
    from sim.model import Order
    shop, ram = own(view, 'workshop'), own(view, 'ram')
    out = [u for u in view.own if u.kind != 'workshop' and u.id not in gone]
    out += [replace(shop, id=k, queue=tuple(q), order=Order(k, 'guard')) for k, q in queues.items()]
    out += [replace(ram, id=960+i, order=Order(960+i, 'idle')) for i in range(rams)]
    return replace(view, own=tuple(out))


@SIM
class PermitTests(unittest.TestCase):
    """One wait buys one ram. Consecutive Views of one seat, written by hand, no World."""
    A, B, C = 940, 950, 951  # an old workshop with a paid ram, and two idle ones
    OLD = {A: ['ram'], B: [], C: []}

    def expired(self, before=OLD, *, mode='threat', seat=1, reverse=False, **changes):
        """Wait with this production until the permit is there. Returns the seat's View clock."""
        run, _ = second(mode, seat=seat, reverse=reverse)
        base = run.agents[seat][0]
        start_view = replace(run.session.observe(seat), stock=(0, 900, 600, 0))
        foe = 3-seat
        full = enemies(start_view, 5)
        full = replace(full, visible=tuple(replace(c, owner=foe) if c.id >= 700 and c.id < 705 else c
                                           for c in full.visible))

        def at(tick, queues, *, stock=None, blind=False, **options):
            view = shops(start_view if blind else full, queues, **options)
            return replace(view, tick=tick, stock=stock or view.stock)
        first = base._gate(at(0, before, **changes))
        self.assertEqual(first.status, 'closed')
        self.assertEqual(base._gate(at(first.until-1, before, **changes)).status, 'closed')
        gate = base._gate(at(first.until, before, **changes))
        self.assertEqual((gate.status, gate.quota, gate.until, gate.news), ('expired', 1, first.until, ''))
        return run, base, at, first.until

    def check_closed(self, base, view, news):
        """The old permit is gone and a whole new wait has begun."""
        gate = base._gate(view)
        self.assertEqual((gate.status, gate.quota, gate.news), ('closed', 0, news))
        self.assertGreater(gate.until, view.tick)
        return gate

    def test_reported_swap_of_two_queues_ends_the_permit(self):
        """The old workshop falls in the interval in which the other one is paid. The total stays 1."""
        for seat in (1, 2):
            for reverse in (False, True):
                with self.subTest(seat=seat, reverse=reverse):
                    run, base, at, t = self.expired(seat=seat, reverse=reverse)
                    orders, _ = base.propose(at(t+4, self.OLD))
                    self.assertEqual(trains(orders), 1)  # the bottom really uses the permit
                    view = at(t+10, {self.B: ['ram'], self.C: []})
                    menu, note, orders = proposal(run, seat, view=view)
                    self.assertEqual((trains(orders), menu.reasons[EXTRA], note['gate'].queued), (0, 'siege-pace', 1))
                    lost = self.check_closed(base, view, 'paid')
                    # The same payment with the old workshop alive starts exactly the same wait.
                    run, base, at, t = self.expired(seat=seat, reverse=reverse)
                    base._gate(at(t+4, self.OLD))
                    both = self.check_closed(base, at(t+10, {**self.OLD, self.B: ['ram']}), 'paid')
                    self.assertEqual((lost.until, lost.queued, both.queued), (both.until, 1, 2))

    def test_a_new_permit_follows_the_new_wait(self):
        _, base, at, t = self.expired()
        base._gate(at(t+4, self.OLD))
        swapped = {self.B: ['ram'], self.C: []}
        gate = self.check_closed(base, at(t+10, swapped), 'paid')
        self.assertEqual(base._gate(at(gate.until-1, swapped)).status, 'closed')
        self.assertEqual(base._gate(at(gate.until, swapped)).status, 'expired')

    def test_only_a_payment_uses_the_permit(self):
        """A lost, cancelled or finished queue and a refused order leave the served wait as it is."""
        idle = {self.B: [], self.C: []}
        for name, queues, options in (
                ('nothing paid', self.OLD, {}), ('queue lost', idle, {}), ('cancelled', {**self.OLD, self.A: []}, {}),
                ('finished', {**self.OLD, self.A: []}, dict(rams=1)),
                ('finished, then the workshop fell', idle, dict(rams=1)),
                ('other goods', {**self.OLD, self.B: ['mangonel']}, {}),
                ('new workshop', {**self.OLD, 952: []}, {})):
            with self.subTest(name):
                _, base, at, t = self.expired()
                gate = base._gate(at(t+6, queues, **options))
                self.assertEqual((gate.status, gate.quota, gate.until, gate.news), ('expired', 1, t, ''))

    def test_every_repayment_is_seen(self):
        lost, cancelled = {self.B: [], self.C: []}, {**self.OLD, self.A: []}
        for name, between, after, options in (
                ('lost, then replaced', lost, {self.B: ['ram'], self.C: []}, {}),
                ('cancelled, then paid again', cancelled, self.OLD, {}),
                ('finished, then paid again', cancelled, self.OLD, dict(rams=1)),
                ('finished while another is paid', self.OLD, {**cancelled, self.C: ['ram']}, dict(rams=1)),
                ('second place of one queue', self.OLD, {**self.OLD, self.A: ['ram', 'ram']}, {}),
                ('new workshop', self.OLD, {**lost, 952: ['ram']}, {})):
            with self.subTest(name):
                _, base, at, t = self.expired()
                self.assertEqual(base._gate(at(t+6, between, rams=options.get('rams', 0) if between != self.OLD else 0)
                                            ).status, 'expired')
                self.check_closed(base, at(t+12, after, **options), 'paid')

    def test_what_the_seat_cannot_tell_ends_the_permit(self):
        for name, queues, options in (('idle workshop fell', {self.A: ['ram'], self.C: []}, {}),
                                      ('unexplained ram', self.OLD, dict(rams=1))):
            with self.subTest(name):
                _, base, at, t = self.expired()
                self.check_closed(base, at(t+6, queues, **options), 'unknown')
        # Nothing could be paid there: too little stock, or no permit yet.
        _, base, at, t = self.expired()
        base._gate(at(t+2, self.OLD, stock=(0, 159, 75, 0)))
        self.assertEqual(base._gate(at(t+6, {self.A: ['ram'], self.C: []})).status, 'expired')
        run, _ = second('threat')
        base = run.agents[1][0]
        first = base._gate(at(0, self.OLD))
        gate = base._gate(at(6, {self.A: ['ram'], self.C: []}))
        self.assertEqual((gate.status, gate.until, gate.news), ('closed', first.until, ''))
        # With audit the learner may have paid one although the gate was closed.
        audit = siege.Stack(base.governor, siege.plan('audit', 4, 'threat'))
        audit._gate(at(0, self.OLD))
        self.assertEqual(audit._gate(at(6, {self.A: ['ram'], self.C: []})).news, 'unknown')

    def test_an_enemy_out_of_sight_does_not_hide_a_payment(self):
        _, base, at, t = self.expired()
        gate = base._gate(at(t+6, {self.B: ['ram'], self.C: []}, blind=True))
        self.assertEqual((gate.status, gate.news, gate.until), ('clear', 'paid', None))
        self.check_closed(base, at(t+12, {self.B: ['ram'], self.C: []}), '')
        _, base, at, t = self.expired()
        self.assertEqual(base._gate(at(t+6, self.OLD, blind=True)).status, 'clear')
        self.assertEqual(base._gate(at(t+12, self.OLD)).status, 'expired')

    def test_after_the_last_ram_dies_one_replacement_is_free(self):
        _, base, at, t = self.expired()
        idle = {self.B: [], self.C: []}
        view = at(t+6, idle)
        dead = tuple(u.id for u in view.own if u.kind == 'ram')
        gate = base._gate(at(t+6, idle, gone=dead))
        self.assertEqual((gate.status, gate.quota), ('first', 1))
        self.check_closed(base, at(t+12, {self.B: ['ram'], self.C: []}, gone=dead), 'paid')

    def test_the_evidence_is_part_of_the_verified_state(self):
        _, base, at, t = self.expired()
        base._gate(at(t+4, self.OLD))
        other = deepcopy(base)
        self.assertEqual(memory.controller(other), memory.controller(base))
        view = at(t+10, {self.B: ['ram'], self.C: []})
        self.assertEqual(other._gate(view), base._gate(view))
        self.assertEqual(memory.controller(other), memory.controller(base))
        again = deepcopy(base)
        self.assertEqual((again._gate(view).news, memory.controller(again)), ('', memory.controller(base)))

    def test_the_real_scene_is_ready_at_tick_0(self):
        """Only the opening of test_loop_siege_sim.QueueGames. Its beats need a real run."""
        for seat in (1, 2):
            for reverse in (False, True):
                with self.subTest(seat=seat, reverse=reverse):
                    yard = cases.Yard(seat, reverse)
                    lost = deepcopy(yard)
                    lost.world.kill(lost.old, 0)
                    for scene_, ready in ((yard, 3), (lost, 2)):
                        menu, note = scene_.proposal()
                        gate = note['gate']
                        self.assertEqual((gate.status, gate.soldiers, gate.threats, gate.fielded),
                                         ('closed', 2, yard.ENEMIES, 1))
                        view = scene_.world.observe(seat)
                        self.assertEqual(sum(u.kind == 'workshop' and not u.queue for u in view.own), ready)
                        self.assertFalse([o for o in menu.options[0].orders if o.actor in (yard.old.id, *yard.idle)])
                    self.assertEqual(len({o.target for o in yard.raze()}), 1)
                    self.assertEqual(yard.world.tick, 0)

    def test_hold_and_push_keep_no_permit(self):
        for mode in ('hold', 'strict'):
            run, _ = second(mode)
            base = run.agents[1][0]
            before = base.loop_state()['wait']
            for tick, queues in ((0, self.OLD), (6, {self.B: ['ram'], self.C: []})):
                _, note = base.propose(replace(shops(run.session.observe(1), queues), tick=tick))
                self.assertEqual((note['gate'].until, note['gate'].news), (None, ''))
            self.assertEqual(base.loop_state()['wait'], before)


class CourseTests(unittest.TestCase):
    """The schedule and the arithmetic of the report. Rows are hand-written."""
    def setUp(self):
        self.course = course.load()
        self.jobs = course.schedule(self.course)

    def row(self, job, **changes):
        rams = dict.fromkeys(('requested', 'rejected', 'paid', 'completed', 'cancelled', 'lost_in_queue', 'open',
                              'fielded', 'lost', 'alive', 'beats', 'escorted', 'idle'), 1)
        result = dict(target='win', status='win', natural=True, rams=rams, escorts=dict(paid=1, completed=1),
                      ram_damage=10, building_damage=20, destroyed=1, producers_destroyed=1, rejected={'ram/move/x': 1},
                      escrow=dict(statuses=dict(held=2), replanned=0, offered=1, deferred=0),
                      pace=dict(statuses=dict(closed=2), soldiers={'1': 2}, paid=dict(off=1), longest=2,
                                over_quota=0, stale=0, **dict.fromkeys(
                          ('beats', 'waits', 'no_enemy_in_sight', 'outnumbered', 'no_known_site',
                           'ram_in_queue', 'offered'), 1)))
        return dict(job=job, pool='p', engine='e', result=dict(result, winners=[job['seat']], **changes))

    def test_schedule_is_frozen_and_paired(self):
        self.assertEqual(self.jobs, course.schedule(course.load()))
        arms = set(self.course['arms'])
        pairs = {}
        for j in self.jobs:
            self.assertEqual(j['split'], 'train')
            pairs.setdefault(j['pair'], []).append(j['subject'])
        self.assertTrue(all(sorted(v) == sorted(arms) for v in pairs.values()))
        self.assertEqual(len(pairs), self.course['openings']*2*len(self.course['opponents']))
        self.assertEqual({j['reverse'] for j in self.jobs}, {False, True})

    def test_second_course_is_new_and_leaves_the_holdout_alone(self):
        from training.loop.study import load_plan
        folder = Path(course.COURSE).parent
        new = course.load(folder/'siege-course-v2.json')
        jobs = course.schedule(new)
        self.assertEqual({j['split'] for j in jobs}, {'train'})
        self.assertFalse({j['seed'] for j in jobs} & {j['seed'] for j in self.jobs})
        self.assertFalse(set(new['opponents']) & set(self.course['opponents']))
        self.assertEqual((new['opening'], new['case'], new['max_timeout']),
                         (self.course['opening'], self.course['case'], self.course['max_timeout']))
        plan = load_plan(folder/'siege-hold-v1.json')
        self.assertFalse(set(new['opponents']) & set(plan['unseen']))
        self.assertEqual(plan['settings']['siege'], course.authority(new['arms']['hold']))
        old = load_plan(folder/'siege-push-v1.json')
        self.assertEqual({k: plan[k] for k in ('gate', 'learner', 'policy', 'max_ece', 'families')},
                         {k: old[k] for k in ('gate', 'learner', 'policy', 'max_ece', 'families')})

    def test_diagnosis_compares_hold_and_base_under_the_training_authority(self):
        from training.loop.study import assignments, load_plan
        folder = Path(course.COURSE).parent
        new, plan = course.load(folder/'siege-course-v3.json'), load_plan(folder/'siege-hold-v1.json')
        jobs, old = course.schedule(new), course.load(folder/'siege-course-v2.json')
        self.assertEqual((len(jobs), {j['split'] for j in jobs}, set(new['arms'])), (64, {'train'}, {'base', 'hold'}))
        self.assertEqual({k: new[k] for k in ('opening', 'case', 'rules', 'book', 'period', 'max_timeout')},
                         {k: old[k] for k in ('opening', 'case', 'rules', 'book', 'period', 'max_timeout')})
        # The games look like the training data, but share no opening with any course or plan.
        self.assertEqual((new['case'], new['opponents'], new['period'], new['max_timeout']),
                         (plan['cases'][0], plan['known'], plan['settings']['period'], plan['learner']['max_censored']))
        self.assertGreaterEqual(new['openings'], plan['learner']['min_families'])
        used = {j['seed'] for j in self.jobs+course.schedule(old)}
        for name in ('siege-hold-v1', 'siege-push-v1', 'structured-v2', 'screen-pilot-v3'):
            used |= {n for group in assignments(load_plan(folder/f'{name}.json')).values() for n in group}
        self.assertFalse({j['seed'] for j in jobs} & used)
        base, hold = (course.entries(new)['arm-'+n] for n in ('base', 'hold'))
        self.assertEqual(dict(base['controller'], kind='fixed'), hold['controller'])
        self.assertEqual(hold['controller'], dict(kind='fixed', scope=plan['settings']['scope'],
                                                  siege=plan['settings']['siege']))
        got = course.report(new, jobs, [], [])
        self.assertEqual((got['authority']['base'], got['experimental']), (got['authority']['hold'], []))
        with self.assertRaisesRegex(ValueError, 'course arm'), TemporaryDirectory() as tmp:
            new['arms']['base']['scope'] = 'order'
            (Path(tmp)/'c.json').write_text(json.dumps(new))
            course.load(Path(tmp)/'c.json')

    def test_the_new_engine_course_keeps_the_question_and_the_gate(self):
        from training.loop import engines
        from training.loop.study import assignments, load_plan
        folder = Path(course.COURSE).parent
        old, new = (course.load(folder/f'siege-course-{v}.json') for v in ('v3', 'v4'))
        plan, before = (load_plan(folder/f'siege-hold-{v}.json') for v in ('v2', 'v1'))
        same = ('opening', 'case', 'rules', 'book', 'period', 'max_timeout', 'arms', 'opponents', 'openings')
        self.assertEqual({k: new[k] for k in same}, {k: old[k] for k in same})
        named = {'name', 'salt', 'first_seed'}
        self.assertEqual({k: v for k, v in plan.items() if k not in named | {'engine', 'profile'}},
                         {k: v for k, v in before.items() if k not in named})
        self.assertEqual((plan['engine'], plan['profile']), (new['engine'], {k: new[k] for k in ('rules', 'book')}))
        self.assertEqual({k for k, v in engines.ORIGINAL.items() if new['engine'][k] == v}, {'rules', 'openings'})
        # The reported opening comes first, with both opponents and mirrors. All others are new.
        jobs = course.schedule(new)
        self.assertEqual((len(jobs), new['known'], {j['split'] for j in jobs}), (72, [2221001], {'train'}))
        self.assertEqual([(j['seed'], j['opponent'], j['reverse']) for j in jobs[:8:2]],
                         [(2221001, o, r) for o in new['opponents'] for r in (False, True)])
        used = {j['seed'] for v in ('v1', 'v2', 'v3') for j in
                course.schedule(course.load(folder/f'siege-course-{v}.json'))}
        for p in folder.glob('*.json'):
            if (p.name != 'siege-hold-v2.json' and json.loads(p.read_bytes())['schema'] == 'ab.loop.study.v1'):
                used |= {n for group in assignments(load_plan(p)).values() for n in group}
        mine = {n for group in assignments(plan).values() for n in group}
        self.assertFalse(({j['seed'] for j in jobs}-{2221001}) & (used | mine))
        self.assertFalse(mine & (used | {j['seed'] for j in jobs}))
        hold = new['controllers']['arm-hold']['controller']
        self.assertEqual((hold['siege'], hold['scope']), (plan['settings']['siege'], plan['settings']['scope']))
        self.assertEqual(new['controllers']['arm-base']['controller'], dict(hold, kind='base'))
        for change in (dict(engine=dict(new['engine'], rules='0'*64)), dict(engine=dict(new['engine'], tree='x')),
                       dict(known=None), dict(schema=course.SCHEMA),
                       dict(controllers=dict(new['controllers'], pressure=new['controllers']['range-pressure']))):
            with self.subTest(list(change)), TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                (Path(tmp)/'c.json').write_text(json.dumps(
                    {k: v for k, v in dict(new, **change).items() if v is not None}))
                course.load(Path(tmp)/'c.json')

    def test_a_known_opening_cannot_fill_a_gap_in_the_new_ones(self):
        self.course = course.load(Path(course.COURSE).parent/'siege-course-v4.json')
        self.jobs = course.schedule(self.course)
        proofs = dict(proven=[digest(j) for j in self.jobs], legacy=0, rejected=[])
        new = [j for j in self.jobs if j['seed'] != 2221001 and j['subject'] == 'hold']
        late = dict(target='unresolved', status='timeout', natural=False)
        # 3 of 32 new games stay below the limit. 4 of 32 do not, 4 of all 36 are no better.
        for n, passed in ((0, True), (3, True), (4, False)):
            open_jobs = new[:n]
            got = course.report(self.course, self.jobs,
                                [self.row(j, **(late if j in open_jobs else {})) for j in self.jobs], [], proofs)
            self.assertEqual((got['precheck']['passed'], got['unresolved_new']['hold']), (passed, round(n/32, 4)))
        # The known opening alone can still fail the course.
        old = [j for j in self.jobs if j['seed'] == 2221001 and j['subject'] == 'hold']
        got = course.report(self.course, self.jobs,
                            [self.row(j, **(late if j in old else {})) for j in self.jobs], [], proofs)
        self.assertEqual((got['precheck']['passed'], got['unresolved_new']['hold'], got['training_eligible']),
                         (False, 0., False))

    def test_precheck_needs_every_planned_game(self):
        rows = [self.row(j) for j in self.jobs]
        def proven(jobs=self.jobs, rejected=()):
            return dict(proven=[digest(j) for j in jobs], legacy=0, rejected=list(rejected))
        size = proven()
        got = course.report(self.course, self.jobs, rows, [], size)
        self.assertEqual((got['precheck']['passed'], got['training_eligible'], got['experimental']), (True, False, ['push']))
        self.assertEqual({k: len(v) for k, v in got['by_opening'].items()},
                         {str(j['seed']): len(got['matched']) for j in self.jobs})
        self.assertEqual(sum(v['hold-base']['pairs'] for v in got['by_opening'].values()), got['complete_pairs'])
        def changed(**pace):
            return [dict(r, result=dict(r['result'], pace=dict(r['result']['pace'], **pace)))
                    if r['job']['subject'] == 'hold' else r for r in rows]
        late = [self.row(j, **(dict(target='unresolved', natural=False) if j['subject'] == 'hold' else {}))
                for j in self.jobs]
        for name, args in dict(
                all_played=(rows[1:], [], size), one_version=([dict(rows[0], engine='f'), *rows[1:]], [], size),
                no_failure=(rows, [dict(error='x')], size), all_replayed=(rows, [], proven(self.jobs[1:])),
                natural_endings=(late, [], size), plan_kept=(changed(stale=1), [], size)).items():
            check = course.report(self.course, self.jobs, *args)['precheck']
            self.assertEqual((check[name], check['passed']), (False, False), name)
        for proofs in (proven([*self.jobs[1:], self.jobs[1]]), proven(rejected=[dict(file='x', reason='y')])):
            self.assertFalse(course.report(self.course, self.jobs, rows, [], proofs)['precheck']['all_replayed'])
        for args in ((rows, [], size, None, ('p', 'other')), ([dict(rows[0], pool='q'), *rows[1:]], [], size)):
            self.assertFalse(course.report(self.course, self.jobs, *args)['precheck']['one_version'])
        self.assertFalse(course.report(self.course, self.jobs, changed(over_quota=1), [], size)['precheck']['passed'])
        self.assertFalse(course.report(self.course, self.jobs, [], [])['precheck']['passed'])

    def test_paid_rams_are_counted_by_their_gate(self):
        """Hand-written ledger rows of the reported fault: a permit until tick 44 pays twice."""
        def row(tick, status, quota, until, *jobs):
            return dict(tick=tick, jobs=list(jobs), siege=dict(pace=dict(status=status, quota=quota, until=until)))
        def job(item='ram', paid=0):
            return dict(verb='train', item=item, paid=paid)
        jobs = [job(), job(), job(), job('archer'), job(paid=None)]
        def count(*rows):
            return course.permits(rows, jobs, lambda k: k == 'ram')
        self.assertEqual(count(row(0, 'off', None, None, 0), row(48, 'expired', 1, 44, 1), row(54, 'expired', 1, 44, 2)),
                         dict(paid=dict(off=1, expired=2), over_quota=0, stale=1))
        self.assertEqual(count(row(48, 'expired', 1, 44, 1), row(98, 'expired', 1, 98, 2)),
                         dict(paid=dict(expired=2), over_quota=0, stale=0))
        self.assertEqual(count(row(48, 'closed', 0, 98, 1, 3), row(54, 'closed', 0, 98, 3, 4)),
                         dict(paid=dict(closed=1), over_quota=1, stale=0))

    def test_strata_and_physical_comparison(self):
        rows = [self.row(j, building_damage=(50 if j['opponent'] == 'pressure' else -20) if j['subject'] == 'hold'
                         else 0) for j in self.jobs]
        got = course.report(self.course, self.jobs, rows, [])
        self.assertEqual({o: v['matched']['hold-base']['building_damage'] for o, v in got['by_opponent'].items()},
                         {'pressure': 50, 'range-pressure': -20})
        self.assertEqual(got['matched']['hold-base']['building_damage'], 15)
        with TemporaryDirectory() as a, TemporaryDirectory() as b:
            for out, tail in ((a, 'x'), (b, 'y')):
                for i, r in enumerate(rows[:3]):
                    end = f'{i}{tail}' if i == 2 else str(i)
                    course.archive.write(Path(out)/'games'/f'{i}{tail}.json.gz', dict(r, hash=end))
            got = course.same(a, b)
        self.assertEqual(got, dict(compared=3, only_new=0, only_old=0, different=[rows[2]['job']]))

    def test_unresolved_and_failed_games_stay_in_the_count(self):
        late = dict(target='unresolved', status='timeout', natural=False)
        rows = [self.row(j, **(late if j['subject'] == 'hold' else {})) for j in self.jobs[:-1]]
        got = course.report(self.course, self.jobs, rows, [dict(error='x')])
        self.assertEqual((got['scheduled'], got['played'], got['missing'], len(got['failed'])),
                         (len(self.jobs), len(rows), 1, 1))
        self.assertEqual(got['terminal_coverage'], 'insufficient')
        self.assertEqual((got['unresolved']['hold'], got['unresolved']['base']), (1., 0.))
        self.assertEqual(got['matched']['hold-audit']['natural'], -1)
        self.assertEqual(got['matched']['push-audit']['ram_damage'], 0)
        self.assertFalse(got['training_eligible'])
        full = [self.row(j) for j in self.jobs]
        self.assertEqual(course.report(self.course, self.jobs, full, [])['terminal_coverage'], 'sufficient')
        for bad in ([*full, full[0]], [self.row(dict(self.jobs[0], seed=1))]):
            with self.assertRaisesRegex(ValueError, 'another schedule'):
                course.report(self.course, self.jobs, bad, [])

    def test_runs_resume_and_keep_failures(self):
        """The archive around the games. The game itself is replaced, nothing is simulated."""
        pool = SimpleNamespace(identity='p', engine='e')
        self.course = cases.written_course(course, 'siege-course-v1')
        jobs = self.jobs[:3]

        def fake(pool, _, preset, job):
            if job == jobs[1] and not seen:
                raise RuntimeError('broken')
            late = dict(target='unresolved', status='timeout', natural=False, winners=[]) if job == jobs[2] else {}
            return cases.written_game(course, self.course, job, dict(self.row(job)['result'], **late))
        seen = []
        with TemporaryDirectory() as out, patch.object(course, 'use_engine'), \
                patch.object(course, 'prepare', return_value=(pool, {})), \
                patch.object(course, 'play', side_effect=fake) as games, \
                patch.object(course, 'replay') as replays, \
                patch.object(course, 'diagnose', side_effect=RuntimeError('no facts')) as reasons, \
                redirect_stderr(StringIO()) as errors:
            first = [course._task(('x', self.course, out, j, False)) for j in jobs]
            self.assertEqual([k is None for k in first], [False, True, False])
            got = course.collect(self.course, self.jobs, out)
            self.assertEqual((got['played'], got['failed'][0]['played'], got['verified']), (2, False, 0))
            seen.append(True)
            # An older receipt keeps its bytes, also when the game is replayed for its diagnosis.
            old = Path(out)/'verified'/course.game_name(self.course, 'p', jobs[2])
            course.archive.write(old, dict(game=digest(['end', jobs[2]]), job=jobs[2]))
            before = old.read_bytes()
            for _ in range(2):
                self.assertTrue(all(course._task(('x', self.course, out, j, True)) for j in jobs))
            self.assertEqual((games.call_count, replays.call_count, reasons.call_count), (4, 4, 2))
            self.assertIn('no facts', errors.getvalue())
            got = course.collect(self.course, self.jobs, out)
            self.assertEqual((got['played'], len(got['failed']), got['failed'][0]['played'], got['verified']),
                             (3, 1, True, 3))
            self.assertEqual((got['proofs'], before), (dict(legacy=1, rejected=[], unproven=0), old.read_bytes()))
            self.assertEqual(got['undecided']['games'][0]['missing'], ['not-replayed'])
            # A later attempt can still explain the game, once.
            reasons.side_effect = lambda run: dict(course.unexplained('x'), cause='progressing', missing=[])
            for _ in range(2):
                course._task(('x', self.course, out, jobs[2], True))
            self.assertEqual((replays.call_count, reasons.call_count), (5, 3))
            got = course.collect(self.course, self.jobs, out)
            self.assertEqual((got['undecided']['causes'][jobs[2]['subject']], len(got['failed']), got['verified']),
                             (dict(progressing=1), 1, 3))

    @SIM
    def test_measure_counts_real_targets_only(self):
        """Hand-written referee events: own fire, soldiers, houses and a refused ram order."""
        from sim.rules import Rules
        def spawn(uid, owner, kind, hp):
            return dict(event='spawn', actor=uid, owner=owner, kind_name=kind, hp=hp, tick=0)
        def hit(source, target, damage, hp, tick):
            return dict(event='damage', actor=source, target=target, damage=damage, hp=hp, tick=tick)
        events = [spawn(1, 1, 'ram', 175), spawn(2, 1, 'knight', 100), spawn(5, 1, 'house', 550),
                  spawn(6, 2, 'house', 200), spawn(7, 2, 'barracks', 1200), spawn(8, 2, 'knight', 100),
                  hit(1, 7, 127, 1073, 4), hit(2, 7, 5, 1068, 6), hit(1, 6, 200, 0, 8), hit(1, 8, 2, 98, 9),
                  hit(8, 5, 9, 541, 9), hit(8, 1, 175, 0, 12),
                  dict(event='death', actor=6, owner=2, source=1, tick=8),
                  dict(event='death', actor=1, owner=1, source=8, tick=12)]
        def job(item, **state):
            return dict(dict(owner=1, verb='train', item=item, accepted=True, paid=0, cost=[0, 160, 75, 0],
                             completed=None, cancelled=None, lost=None), **state)
        gate = dict(status='closed', quota=0, until=None, threats=0, soldiers=1, goal=True, queued=0, breaches=[])
        note = dict(status='held', replanned=False, breaches=[6], deferred=[{}], pace=gate)
        row = dict(seat=1, tick=0, jobs=[0, 4], siege=note, issued=[dict(actor=1, verb='move'), dict(actor=2, verb='guard')],
                   receipts=[dict(accepted=False, reason='blocked'), dict(accepted=True, reason='')])
        session = SimpleNamespace(referee_events=lambda: events, hz=2, done=True, time=30.,
                                  turn=SimpleNamespace(status='timeout', winners=()),
                                  observe=lambda k: SimpleNamespace(allies=(1,)))
        run = SimpleNamespace(session=session, rules=Rules.load(), label=lambda k: 'unresolved',
                              decisions=[dict(seat=1, selected=['archer_full', 'base'])],
                              ledger=SimpleNamespace(rows=[row, dict(row, seat=2)], jobs=[
                                  job('ram', completed=5, lost=12), job('ram', lost=9), job('ram'),
                                  job('ram', accepted=False, paid=None), job('knight', completed=3)]))
        got = course.measure(run, 1, dict(beats=4, escorted=2, idle=1))
        rams = got['rams']
        self.assertEqual([rams[k] for k in ('requested', 'rejected', 'paid', 'completed', 'lost_in_queue', 'open')],
                         [4, 1, 3, 1, 1, 1])
        self.assertEqual((rams['fielded'], rams['lost'], rams['alive'], rams['spent']), (1, 1, 0, [0, 480, 225, 0]))
        self.assertEqual((got['ram_damage'], got['building_damage'], got['destroyed'], got['producers_destroyed']),
                         (327, 332, 1, 0))
        self.assertEqual([(t['id'], t['hp'], t['by_ram']) for t in got['targets']], [(6, 0, True), (7, 1068, False)])
        self.assertEqual((got['rejected'], got['natural']), ({'ram/move/blocked': 1}, False))
        self.assertEqual({k: got['pace'][k] for k in ('beats', 'waits', 'longest', 'no_enemy_in_sight', 'soldiers')},
                         dict(beats=1, waits=1, longest=1, no_enemy_in_sight=1, soldiers={'1': 1}))
        self.assertEqual({k: got['pace'][k] for k in ('paid', 'over_quota', 'stale')},
                         dict(paid=dict(closed=1), over_quota=1, stale=0))

    def test_empty_report_claims_nothing(self):
        got = course.report(self.course, self.jobs, [], [])
        self.assertEqual((got['complete_pairs'], got['matched'], got['terminal_coverage']), (0, {}, 'insufficient'))


class ProofTests(unittest.TestCase):
    """One replay proof per played task. Written games, the first matched pair of the v3 course."""
    def setUp(self):
        self.course = cases.written_course(course)
        self.jobs = course.schedule(self.course)[:2]
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)

    def row(self, job, end=None, **changes):
        result = CourseTests.row(self, job)['result']
        return cases.written_game(course, self.course, job, dict(result, **changes), end=end)

    def store(self, *rows):
        for r in rows:
            course.archive.write(self.path('games', r), r)

    def path(self, folder, row):
        return self.out/folder/course.game_name(self.course, row['pool'], row['job'])

    def check(self):
        return course.collect(self.course, self.jobs, self.out)

    def assert_refused(self, *reasons, proven=1):
        got = self.check()
        self.assertEqual((got['precheck']['all_replayed'], got['precheck']['passed'], got['verified']),
                         (False, False, proven))
        self.assertEqual([r['reason'] for r in got['proofs']['rejected']], list(reasons))
        # An ending without its replay is no ending yet. Nothing else may move.
        self.assertFalse(got['precheck']['natural_endings'])
        self.assertTrue(all(v for k, v in got['precheck'].items()
                            if k not in ('all_replayed', 'natural_endings', 'passed')))
        self.assertEqual((got['played'], got['training_eligible']), (2, False))

    def legacy(self, row):
        """The receipt written before the full proof."""
        return dict(game=row['hash'], job=row['job'])

    def test_every_game_needs_its_own_proof(self):
        first, second = rows = [self.row(j) for j in self.jobs]
        self.store(*rows)
        names = [self.path('verified', r) for r in rows]
        self.assert_refused(proven=0)
        course.archive.write(names[0], course.evidence(self.course, first))
        self.assert_refused()  # missing
        # The reported fault: a byte copy of the first proof counted as the second.
        copyfile(names[0], names[1])
        wrong = course._differences(*(course.evidence(self.course, r) for r in rows))
        self.assertIn('job', wrong)
        self.assert_refused('different-'+'-'.join(wrong))
        names[1].unlink()
        course.archive.write(names[1], course.evidence(self.course, second))
        got = self.check()
        self.assertEqual((got['precheck']['passed'], got['verified'], got['training_eligible']), (True, 2, False))
        self.assertEqual(got['proofs'], dict(legacy=0, rejected=[], unproven=0))
        copyfile(names[0], names[1].with_name('0copy.json.gz'))
        self.assert_refused('no-such-game', proven=2)

    def test_a_receipt_without_the_result_is_only_history(self):
        """The reported fault: two unresolved games became wins, and their old receipts still passed them."""
        late = dict(target='unresolved', status='timeout', natural=False, winners=[])
        true = [self.row(j, **late) for j in self.jobs]
        self.store(*(self.row(j) for j in self.jobs))  # the same games with a consistent wrong result
        for r in true:
            course.archive.write(self.path('verified', r), self.legacy(r))
        got = self.check()
        self.assertEqual((got['verified'], got['proofs']), (0, dict(legacy=2, rejected=[], unproven=2)))
        self.assertEqual({k for k, v in got['precheck'].items() if not v},
                         {'all_replayed', 'natural_endings', 'passed'})
        # A full proof of the true games does not cover the wrong results either.
        for r in true:
            course.archive.write(self.path('reverified', r), course.evidence(self.course, r))
        self.assert_refused('different-result', 'different-result', proven=0)

    def test_an_upgraded_proof_stands_beside_the_old_receipt(self):
        first, second = rows = [self.row(j) for j in self.jobs]
        self.store(*rows)
        course.archive.write(self.path('verified', first), course.evidence(self.course, first))
        course.archive.write(self.path('verified', second), self.legacy(second))
        self.assert_refused()
        path = self.path('reverified', second)
        for proof in (self.legacy(second), course.evidence(self.course, first)):
            course.archive.write(path, proof)
            got = self.check()
            self.assertEqual((got['verified'], got['precheck']['passed']), (1, False))
            self.assertTrue(got['proofs']['rejected'][0]['reason'].startswith('different-'))
            self.assertEqual(got['proofs']['rejected'][0]['file'], f'reverified/{path.name}')
            path.unlink()
        course.archive.write(path, course.evidence(self.course, second))
        got = self.check()
        self.assertEqual((got['precheck']['passed'], got['verified'], got['proofs']),
                         (True, 2, dict(legacy=1, rejected=[], unproven=0)))
        copyfile(self.path('verified', first), self.path('reverified', first))
        self.assert_refused('repeated', proven=2)

    def test_a_pinned_course_only_counts_games_of_its_engine(self):
        self.course = cases.written_course(course, 'siege-course-v4')
        self.jobs = course.schedule(self.course)[:2]
        rows = [self.row(j) for j in self.jobs]
        self.store(*rows)
        for r in rows:
            course.archive.write(self.path('verified', r), course.evidence(self.course, r))
        got = self.check()
        self.assertEqual((got['verified'], got['unresolved_new']), (2, dict(base=None, hold=None)))
        self.assertEqual((got['known_openings'], got['precheck']['natural_endings']), ([2221001], False))
        path = self.path('games', rows[0])
        other = dict(rows[0]['build'], sim='0'*64)
        moved = cases.written_game(course, self.course, self.jobs[0], rows[0]['result'], engine=digest(other))
        for row in ({k: v for k, v in rows[0].items() if k != 'build'}, dict(rows[0], build=other),
                    dict(moved, build=other), dict(moved, build=rows[0]['build'])):
            path.unlink()
            course.archive.write(path, row)
            with self.assertRaisesRegex(ValueError, "course's engine"):
                self.check()

    def test_a_folder_belongs_to_one_course_code_and_engine(self):
        pool = SimpleNamespace(identity='p', engine='e')
        with self.assertRaisesRegex(ValueError, 'no frozen schedule'):
            course.claim(self.course, self.jobs, pool, self.out, new=False)
        course.claim(self.course, self.jobs, pool, self.out, new=True)
        before = (self.out/'schedule.json.gz').read_bytes()
        for new in (True, False):
            course.claim(self.course, self.jobs, pool, self.out, new=new)
            for change, name in ((dict(pool=SimpleNamespace(identity='p', engine='f')), 'engine'),
                                 (dict(pool=SimpleNamespace(identity='q', engine='e')), 'pool'),
                                 (dict(course=dict(self.course, name='x')), 'course')):
                args = dict(dict(course=self.course, jobs=self.jobs, pool=pool), **change)
                with self.assertRaisesRegex(ValueError, f'another {name}.*original engine and code'):
                    course.claim(**args, out=self.out, new=new)
        self.assertEqual((self.out/'schedule.json.gz').read_bytes(), before)
        (self.out/'schedule.json.gz').unlink()
        self.store(self.row(self.jobs[0]))
        with self.assertRaisesRegex(ValueError, 'no frozen schedule'):
            course.claim(self.course, self.jobs, pool, self.out, new=True)

    def test_equal_end_states_stay_two_proofs(self):
        """Two arms can play the same physical game. The task decides, not the end state."""
        rows = [self.row(j, end='same') for j in self.jobs]
        self.store(*rows)
        for r in rows:
            course.archive.write(self.path('verified', r), course.evidence(self.course, r))
        self.assertTrue(self.check()['precheck']['passed'])
        for r, other in zip(rows, reversed(rows), strict=True):
            self.path('verified', r).unlink()
            course.archive.write(self.path('verified', r), course.evidence(self.course, other))
        self.assertEqual(self.check()['verified'], 0)

    def test_every_field_is_bound(self):
        first, second = rows = [self.row(j) for j in self.jobs]
        self.store(*rows)
        course.archive.write(self.path('verified', first), course.evidence(self.course, first))
        path, good = self.path('verified', second), course.evidence(self.course, second)
        bad = {k: dict(good, **{k: 'other'}) for k in good}
        bad['extra'] = dict(good, extra=1)
        bad.update({f'no-{k}': {n: v for n, v in good.items() if n != k} for k in good})
        for name, proof in bad.items():
            with self.subTest(name):
                course.archive.write(path, proof)
                self.assertEqual((self.check()['precheck']['all_replayed'], self.check()['verified']), (False, 1))
                path.unlink()
        course.archive.write(path, good)
        self.assertTrue(self.check()['precheck']['passed'])
        whole = path.read_bytes()
        for blob in (whole[:len(whole)//2], b'', b'text'):
            path.write_bytes(blob)
            self.assert_refused('unreadable')
        course.archive.write(path.with_name('other-'+path.name), [good])
        path.write_bytes(whole)
        self.assert_refused('unreadable', proven=2)

    def test_proof_of_an_unplayed_or_older_game(self):
        first, second = rows = [self.row(j) for j in self.jobs]
        self.store(first)
        for r in rows:
            course.archive.write(self.path('verified', r), course.evidence(self.course, r))
        got = self.check()
        self.assertEqual((got['verified'], [r['reason'] for r in got['proofs']['rejected']]), (1, ['no-such-game']))
        self.path('verified', second).unlink()
        self.store(second)
        # The proof of the same task under earlier code.
        old = dict(second, pool='earlier')
        course.archive.write(self.path('verified', old), course.evidence(self.course, old))
        self.assert_refused('no-such-game')

    def test_games_must_be_the_scheduled_match(self):
        first, second = (self.row(j) for j in self.jobs)
        self.store(first)
        with self.assertRaisesRegex(ValueError, 'another task'):
            course.archive.write(self.out/'games'/'0copy.json.gz', first)
            self.check()
        (self.out/'games'/'0copy.json.gz').unlink()
        other = course.schedule(self.course)[4]
        for name, row, message in (
                ('relabelled arm', dict(first, job=second['job']), 'not the scheduled match'),
                ('relabelled seat', dict(first, job=other), 'not the scheduled match'),
                ('ledger', dict(second, jobs=[dict(x=1)]), 'contradicts'),
                ('end state', dict(second, hash='x'), 'contradicts'),
                ('engine', dict(second, engine='x'), 'contradicts'),
                ('match', dict(second, match='x'), 'contradicts'),
                ('ending', dict(second, result=dict(second['result'], status='timeout')), 'ending|outcome'),
                ('natural', dict(second, result=dict(second['result'], target='unresolved', status='timeout',
                                                     winners=[])), 'ending')):
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                self.store(row)
                try:
                    self.check()
                finally:
                    self.path('games', row).unlink()

    def test_the_frozen_schedule_is_the_reference(self):
        rows = [self.row(j) for j in self.jobs]
        self.store(*rows)
        for r in rows:
            course.archive.write(self.path('verified', r), course.evidence(self.course, r))
        path = self.out/'schedule.json.gz'
        frozen = dict(course=self.course, jobs=self.jobs, pool='p', engine='e')
        course.archive.write(path, frozen)
        self.assertTrue(self.check()['precheck']['passed'])
        path.unlink()
        course.archive.write(path, dict(frozen, engine='new'))
        self.assertEqual((self.check()['precheck']['one_version'], self.check()['precheck']['passed']), (False, False))
        for changed in (dict(jobs=self.jobs[:1]), dict(course=dict(self.course, max_timeout=1))):
            path.unlink()
            course.archive.write(path, dict(frozen, **changed))
            with self.assertRaisesRegex(ValueError, 'another schedule'):
                self.check()

    def test_a_diagnosis_changes_nothing_else(self):
        late = dict(target='unresolved', status='timeout', natural=False, winners=[])
        first, second = rows = [self.row(self.jobs[0]), self.row(self.jobs[1], **late)]
        self.store(*rows)
        for r in rows:
            course.archive.write(self.path('verified', r), course.evidence(self.course, r))
        plain, path = self.check(), self.path('diagnosed', second)
        self.assertEqual((plain['unresolved'], plain['precheck']['natural_endings'], plain['precheck']['all_replayed']),
                         (dict(base=0., hold=1.), False, True))
        self.assertEqual((plain['undecided']['causes'], plain['undecided']['games'][0]['missing']),
                         (dict(base={}, hold={'insufficient-evidence': 1}), ['not-replayed']))
        proof = course.evidence(self.course, second)
        for cause in course.CAUSES:
            found = dict(schema=course.DIAGNOSIS, cause=cause, signals=[], missing=[], seats={})
            course.archive.write(path, dict(proof=proof, diagnosis=found))
            got = self.check()
            self.assertEqual(got['undecided']['causes']['hold'], {cause: 1})
            self.assertEqual({k: v for k, v in got.items() if k != 'undecided'},
                             {k: v for k, v in plain.items() if k != 'undecided'})
            path.unlink()
        for doc, reason in (
                (dict(proof=course.evidence(self.course, first), diagnosis=found), 'diagnosis-of-different-'),
                (dict(proof=dict(proof, result='x'), diagnosis=found), 'diagnosis-of-different-result'),
                (dict(proof=proof, diagnosis=dict(found, cause='win')), 'other-diagnosis-version'),
                (dict(proof=proof, diagnosis=dict(found, schema='x')), 'other-diagnosis-version'),
                (dict(proof=proof), 'diagnosis-unreadable'), ([], 'diagnosis-unreadable')):
            course.archive.write(path, doc)
            game, = self.check()['undecided']['games']
            self.assertEqual((game['cause'], len(game['missing'])), ('insufficient-evidence', 1))
            self.assertTrue(game['missing'][0].startswith(reason), game['missing'])
            path.unlink()


@SIM
class ReplayTests(unittest.TestCase):
    """Real matches of the frozen courses at tick 0. The clock and the losses below are edited, not played."""
    @classmethod
    def setUpClass(cls):
        cls.course = cases.running_course(course)
        cls.jobs = course.schedule(cls.course)
        cls.pool, cls.preset = course.prepare(cls.course)

    def row(self, setup, job):
        plan, pool, preset = setup
        run, _ = course.start(pool, plan, preset, job)
        end = dict(target='unresolved', status='timeout', natural=False, winners=[])
        row = dict(job=job, pool=pool.identity, engine=pool.engine, match=run.match, hash=run.session.checksum,
                   result=end, snapshot=run.snapshot(), execution=run.ledger.rows, jobs=run.ledger.jobs)
        if 'engine' in plan:
            row['build'] = course.build_id()
        return json.loads(json.dumps(row))

    def test_real_openings_match_their_schedule(self):
        for name in ('v1', 'v2', 'v3', 'v4'):
            plan = course.load(Path(course.COURSE).parent/f'siege-course-{name}.json')
            if ('engine' in plan) != ('engine' in self.course):
                # Rules and openings are equal in both, so only the engine itself can tell.
                with self.assertRaisesRegex(ValueError, 'the loaded simulator differs in kernel, build$'):
                    course.prepare(plan)
                continue
            setup = plan, *course.prepare(plan)
            jobs = course.schedule(plan)[:4*len(plan['arms'])]
            for job in jobs:
                row = self.row(setup, job)
                course.recorded(plan, row)
                with self.assertRaisesRegex(ValueError, 'scheduled match'):
                    course.recorded(plan, dict(row, job=jobs[jobs.index(job)-1]))

    def test_a_replay_repeats_the_recorded_result(self):
        row = self.row((self.course, self.pool, self.preset), self.jobs[1])
        with patch.object(course, 'measure', return_value=row['result']) as facts:
            run = course.replay(self.pool, self.course, self.preset, row)
            self.assertEqual(facts.call_args.args[1:], (row['job']['seat'], dict(beats=0, escorted=0, idle=0)))
            self.assertEqual((run.session.tick, len(run.trail), run.snapshot()), (0, 1, row['snapshot']))
            with self.assertRaisesRegex(ValueError, 'recorded result'):
                course.replay(self.pool, self.course, self.preset, dict(row, result=dict(row['result'], status='win')))
            with self.assertRaisesRegex(ValueError, 'recorded game'):
                course.replay(self.pool, self.course, self.preset, dict(row, hash='x'))

    def test_both_seats_can_hold_the_same_control(self):
        """The seats differ only in place: same menu, same refusals and same reservation at tick 0."""
        from training.loop.runner import Runner
        job = self.jobs[0]
        for arm in ('arm-base', 'arm-hold'):
            for reverse in (False, True):
                game, players, bindings = self.pool.bind(
                    {1: arm, 2: arm}, job['case']['game'], seed=job['seed'], reverse=reverse, book=self.preset)
                run = Runner(game, players, seed=job['seed'], family=job['family'], salt=job['salt'], reverse=reverse,
                             bindings=bindings, book=self.preset, source='synthetic', engine=self.pool.engine)
                self.assertEqual(run.players[1], run.players[2])
                one, two = (run.preview(k) for k in (1, 2))
                self.assertEqual([one[k] for k in ('tick', 'mask', 'suggested', 'expert')],
                                 [two[k] for k in ('tick', 'mask', 'suggested', 'expert')])
                notes = [proposal(run, k)[1]['hold'] for k in (1, 2)]
                self.assertEqual(notes[0], notes[1])
                self.assertEqual(run.session.tick, 0)

    def test_an_old_receipt_is_upgraded_only_by_a_true_replay(self):
        """Real controllers and snapshots at tick 0. Only the referee summary is given, nothing is played."""
        jobs, setup = self.jobs[:2], (self.course, self.pool, self.preset)
        true = [self.row(setup, j) for j in jobs]
        win = [dict(r, result=dict(r['result'], target='win', status='win', natural=True, winners=[r['job']['seat']]))
               for r in true]
        names = [course.game_name(self.course, self.pool.identity, j) for j in jobs]

        def verify(out, rows):
            """Archive rows with old receipts and verify them twice. The replay finds the true result."""
            for name, r in zip(names, rows, strict=True):
                course.archive.write(out/'games'/name, r)
                course.archive.write(out/'verified'/name, dict(game=r['hash'], job=r['job']))
            before = {p: p.read_bytes() for p in out.rglob('*.gz')}
            with patch.object(course, 'use_engine'), patch.object(course, 'play') as games, \
                    patch.object(course, 'measure', side_effect=[r['result'] for r in true]*2) as replays, \
                    patch.object(course, 'diagnose', return_value=course.unexplained('x')):
                got = [[course._task(('x', self.course, str(out), j, True)) for j in jobs] for _ in range(2)]
                self.assertFalse(games.called)
            self.assertEqual({p: p.read_bytes() for p in before}, before)
            rows = {n: course.archive.read(out/'games'/n) for n in names}
            return got, replays.call_count, course.prove(self.course, rows, out), len(list((out/'failed').glob('*')))
        with TemporaryDirectory() as a, TemporaryDirectory() as b:
            got, replays, proofs, failed = verify(Path(a), true)
            self.assertEqual((got, replays, failed), ([names, names], 2, 0))  # the second pass had nothing to do
            self.assertEqual(proofs, dict(proven=[digest(r['job']) for _, r in sorted(zip(names, true, strict=True),
                                                                                      key=lambda x: x[0])],
                                          legacy=2, rejected=[]))
            got, replays, proofs, failed = verify(Path(b), win)
            self.assertEqual((got, replays, failed), ([[None, None]]*2, 4, 2))
            self.assertEqual(proofs, dict(proven=[], legacy=2, rejected=[]))
            self.assertFalse((Path(b)/'reverified').exists())

    def test_the_original_code_verifies_and_never_plays(self):
        """A copy of this code without engines.py stands for the checkout of an older folder."""
        from training.loop import engines
        from training.loop.pool import _tree
        project, engine = Path(course.COURSE).parents[2], engines.package().parent
        folder = Path(course.COURSE).parent
        plan = course.load(folder/'siege-course-v3.json')
        with TemporaryDirectory() as tmp:
            code, out = Path(tmp)/'code', Path(tmp)/'out'
            for name in ('training/loop', 'tools'):
                copytree(project/name, code/name, ignore=ignore_patterns('__pycache__'))
            old = code/'training/loop'
            (old/'engines.py').unlink()
            study = (old/'study.py').read_text(encoding='utf8')
            (old/'study.py').write_text(study.replace('import engines, games', 'import games'), encoding='utf8')
            build = digest(dict(course.build_id(), loop=_tree(old)))
            pool = SimpleNamespace(engine=build, identity=digest(dict(entries=course.entries(plan), engine=build,
                                                                      receipts={})))
            def tool(*args, path=code):
                return subprocess.run([sys.executable, '-P', '-B', str(project/'tools/loop_siege_course.py'), *args,
                                       '--course', str(folder/'siege-course-v3.json'), '--engine', str(engine),
                                       '--out', str(out)], env={'PATH': '/usr/bin:/bin', 'PYTHONPATH': str(path)},
                                      capture_output=True, text=True, check=False, timeout=100)
            self.assertIn('can only verify', tool('run').stderr)
            course.claim(plan, course.schedule(plan), pool, out, new=True)
            done = tool('verify')
            self.assertEqual((done.returncode, json.loads(done.stdout or '{}').get('played')), (0, 0), done.stderr)
            if 'engine' in self.course:
                self.assertIn('is not a clean plain clone of AOE2_sim 85603a49',
                              tool('verify', '--code', str(code), path=project).stderr)
            elif (engine/'.git').is_dir():
                self.assertIn('another engine, pool', tool('verify', path=project).stderr)
                done = tool('verify', '--code', str(code), path=project)
                self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual([p.name for p in out.iterdir()], ['schedule.json.gz'])

    def late(self, edit=lambda w, own, note: None, *, notes=(2400, 2700)):
        """An unresolved end of one opening. edit(world, own, second) is called at every noted second."""
        row = self.row((self.course, self.pool, self.preset), self.jobs[1])
        _, bindings = course.start(self.pool, self.course, self.preset, self.jobs[1])
        run = course.Watched.restore(row['snapshot'], bindings, engine=self.pool.engine)
        world = run.session._world

        def own(seat, kind):
            return [u for u in world.units.values() if (u.owner, u.kind) == (seat, kind)]
        for second in (*notes, 3000):
            world.tick = second*world.hz
            edit(world, own, second)
            run.trail.append(run._sample())
        world.outcome = dict(status='timeout', winners=[])
        return run

    def strand(self, world, own):
        """What the replays found: the town center is gone and the villagers cannot unload."""
        world.kill(own(1, 'town_center')[0], own(2, 'scout')[0].id)
        for u, r in zip(own(1, 'villager'), ('wood', 'food', 'gold'), strict=False):
            u.cargo, u.cargo_kind = 10, r

    def test_cargo_without_a_place(self):
        run = self.late(lambda w, own, t: self.strand(w, own) if t == 2400 else None)
        got = course.diagnose(run)
        self.assertEqual((got['cause'], got['signals'], got['missing']), ('storage-blocked', ['storage-blocked:1'], []))
        seat, foe = got['seats']['1'], got['seats']['2']
        self.assertEqual((seat['depots'], seat['workers']['stranded_cargo'], seat['workers']['full']),
                         ({}, [10, 10, 10, 0], 3))
        self.assertEqual(seat['affordable_depots'], ['lumber_camp', 'mill', 'mining_camp'])
        self.assertIn('stable', seat['producers'])
        self.assertEqual((foe['depots'], foe['affordable_depots']), (dict(town_center=1), []))
        self.assertEqual(seat['windows']['600']['stock'], [[400, 400, 300, 0]]*2)
        # The game and its label are as before.
        self.assertEqual((run.session.turn.status, run.label(1), run.label(2)), ('timeout', 'unresolved', 'unresolved'))
        json.dumps(got, allow_nan=False)

        def rebuild(world, own, second):
            if second == 2400:
                self.strand(world, own)
            elif second == 3000:
                spot = next((x+.5, y+.5) for x in range(5, 40) for y in range(5, 40)
                            if all(world.grid.buildable(x+i, y+j, 'land') for i in (-1, 0, 1) for j in (-1, 0, 1))
                            and all(abs(u.x-x)+abs(u.y-y) > 5 for u in world.units.values()))
                size = world.players[1].types['lumber_camp'].footprint
                world.spawn(1, 'lumber_camp', spot if size % 2 else (spot[0]-.5, spot[1]-.5), hp=1, foundation=True)
        got = course.diagnose(self.late(rebuild))
        self.assertEqual((got['signals'], got['seats']['1']['foundations']),
                         (['cargo-undelivered:1'], dict(lumber_camp=1)))
        self.assertEqual((got['cause'], got['missing']), ('insufficient-evidence', ['no-known-cause']))

    def test_flows_damage_and_pace(self):
        def trade(share):
            def edit(world, own, second):
                p, hut = world.players[1], own(2, 'barracks')[0]
                if second != 2850:
                    return
                worker, hall = own(1, 'villager')[0], own(1, 'town_center')[0]
                p.stock[1] += 10
                p.log_cost('delivered', (0, 10, 0, 0))
                world.event('delivery', worker.id, target=hall.id, resource='wood', amount=10)
                p.stock[0] -= 50
                p.log_cost('spent', (50, 0, 0, 0))
                world.event('queued', hall.id, item='villager', cost=(50, 0, 0, 0))
                loss = share*sum(u.hp for u in world.units.values() if u.owner == 2 and u.kind in world._producers)
                hut.hp -= loss
                world.event('damage', own(1, 'scout')[0].id, target=hut.id, damage=loss, hp=hut.hp)
                world.event('damage', own(1, 'scout')[0].id, target=own(1, 'house')[0].id, damage=9, hp=1)
            return edit
        # 600 of 3000 seconds, so a fifth of the producers' health is the pace of one more match.
        for share, cause in ((.01, 'tactical-stall'), (.198, 'tactical-stall'), (.202, 'progressing')):
            with self.subTest(share):
                got = course.diagnose(self.late(trade(share), notes=(2400, 2700, 2850)))
                self.assertEqual((got['cause'], got['missing']), (cause, []))
        seat = got['seats']['1']
        window = seat['windows']['600']
        self.assertEqual((window['delivered'], window['spent'], window['stock'][1], window['unexplained']),
                         ([0, 10, 0, 0], [50, 0, 0, 0], [350, 410, 300, 0], [0]*4))
        self.assertEqual((set(window['dealt']), seat['last']),
                         ({'buildings'}, dict(delivery=2850., payment=2850., building_damage=2850.)))
        self.assertEqual(got['seats']['2']['windows']['600']['taken'], window['dealt'])
        self.assertEqual(got['signals'], ['working:1', 'attacking:1', 'losing-producers:2'])
        # The ledger never saw that payment, and the producer shows no queue: nothing is paid and open.
        self.assertEqual(seat['paid_queue'], [])

    def test_what_is_not_known_is_named(self):
        def gift(world, own, second):
            if second == 2700:
                world.players[2].stock[2] += 100
        self.assertEqual(course.diagnose(self.late(gift))['missing'], ['stock-unexplained:2'])
        self.assertEqual(course.diagnose(self.late(notes=(2700,)))['cause'], 'insufficient-evidence')
        idle = course.diagnose(self.late())
        self.assertEqual((idle['cause'], idle['signals'], idle['missing']),
                         ('insufficient-evidence', [], ['no-known-cause']))
        run = self.late(lambda w, own, t: self.strand(w, own) if t == 2400 else None)
        run.session._world.events.pop()
        got = course.diagnose(run)
        self.assertEqual((got['cause'], got['missing'], got['signals']),
                         ('insufficient-evidence', ['events-events_incomplete'], ['storage-blocked:1']))
        run = self.late()
        run.trail[0]['tick'] = 2500*2
        del run.trail[1:-1]
        self.assertIn('history-under-600s', course.diagnose(run)['missing'])
        run = self.late()
        from sim.model import Job
        stable = next(u for u in run.session._world.units.values() if u.kind == 'stable')
        stable.queue.append(Job('scout', 9, (80, 0, 0, 0)))
        self.assertEqual({k: v['paid_queue'] for k, v in course.diagnose(run)['seats'].items()},
                         {'1': 'unknown', '2': []})
        run.session._world.outcome = dict(status='win', winners=[1])
        with self.assertRaisesRegex(ValueError, 'only an unresolved'):
            course.diagnose(run)


if __name__ == '__main__':
    unittest.main()

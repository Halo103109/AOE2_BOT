"""Live siege reservation and escorts. Tick 0 views and pure functions, no game is played here."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from loop_cases import SIM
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
        plan = load_plan(folder/'siege-push-v1.json')
        sources = dict(rules=Rules.load().export(), book=course.book(course.load()))
        study = Study(plan, **sources)
        for name in ('base', 'rule'):
            self.assertEqual(study.entries[name]['controller']['siege'], plan['settings']['siege'])
        self.assertNotIn('siege', study.entries['pressure']['controller'])
        plan['settings']['siege']['schema'] = 'ab.loop.siege.v0'
        with self.assertRaisesRegex(ValueError, 'version'):
            Study(plan, **sources)
        self.assertNotIn('siege', Study(load_plan()).authority)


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
                      pace=dict(statuses=dict(closed=2), soldiers={'1': 2}, longest=2, **dict.fromkeys(
                          ('beats', 'waits', 'no_enemy_in_sight', 'outnumbered', 'no_known_site',
                           'ram_in_queue', 'offered'), 1)))
        return dict(job=job, engine='e', result=dict(result, **changes))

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
        jobs = self.jobs[:3]

        def fake(pool, _, preset, job):
            if job == jobs[1] and not seen:
                raise RuntimeError('broken')
            return dict(self.row(job), pool='p', hash=digest(job))
        seen = []
        with TemporaryDirectory() as out, patch.object(course, 'use_engine'), \
                patch.object(course, 'prepare', return_value=(pool, {})), \
                patch.object(course, 'play', side_effect=fake) as games, \
                patch.object(course, 'replay', side_effect=lambda p, c, b, row: dict(game=row['hash'], job=row['job'])):
            first = [course._task(('x', self.course, out, j, False)) for j in jobs]
            self.assertEqual([k is None for k in first], [False, True, False])
            got = course.collect(self.course, self.jobs, out)
            self.assertEqual((got['played'], got['failed'][0]['played'], got['verified']), (2, False, 0))
            seen.append(True)
            for _ in range(2):
                self.assertTrue(all(course._task(('x', self.course, out, j, True)) for j in jobs))
            self.assertEqual(games.call_count, 4)
            got = course.collect(self.course, self.jobs, out)
            self.assertEqual((got['played'], len(got['failed']), got['failed'][0]['played'], got['verified']),
                             (3, 1, True, 3))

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
        gate = dict(status='closed', threats=0, soldiers=1, goal=True, queued=0, breaches=[])
        note = dict(status='held', replanned=False, breaches=[6], deferred=[{}], pace=gate)
        row = dict(seat=1, siege=note, issued=[dict(actor=1, verb='move'), dict(actor=2, verb='guard')],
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

    def test_empty_report_claims_nothing(self):
        got = course.report(self.course, self.jobs, [], [])
        self.assertEqual((got['complete_pairs'], got['matched'], got['terminal_coverage']), (0, {}, 'insufficient'))


if __name__ == '__main__':
    unittest.main()

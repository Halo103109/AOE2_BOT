"""Real short games of the reported openings. Needs a simulator, plays up to 240 game seconds each.

    PYTHONPATH="$ENGINE:$PWD:$PWD/tests" python -P -B -m unittest -v test_loop_siege_sim
"""
from copy import deepcopy
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from loop_cases import SIM
from siege_cases import ARCHER, EXTRA, FULL, RAM, STOCK, Yard, course_tool, running_course, second, start
from training.loop import memory
from training.loop.branches import intervene
from training.loop.runner import Runner

course = course_tool()
LONG = dict(limit_s=240)


def play(run, seconds):
    while not run.session.done and run.session.time < seconds:
        run.step()
    return run


def bought(run, seat=1):
    return [(j['paid'], j['item'], tuple(j['cost'])) for j in run.ledger.jobs
            if j['owner'] == seat and j['paid'] is not None]


def notes(run, seat=1):
    return [r['siege'] for r in run.ledger.rows if r['seat'] == seat]


@SIM
class ReservationGames(unittest.TestCase):
    def assert_clean(self, run, seat=1):
        rows = [r for r in run.ledger.rows if r['seat'] == seat]
        self.assertTrue(all(a['accepted'] for r in rows for a in r['receipts']))
        self.assertTrue(all(j['cancelled'] is None for j in run.ledger.jobs if j['owner'] == seat))

    def test_the_bottom_alone_keeps_its_reservation(self):
        from sim.settlement import Decisions
        run, _ = start('old')
        run.step({1: 0})
        view = run.session.observe(1)
        self.assertEqual((view.stock, bought(run)), (STOCK, []))
        self.assertEqual(Decisions(run.agents[1][0], view).siege.name, 'ram')

    def test_the_old_learner_really_spends_it(self):
        for mode in ('old', 'audit'):
            run, _ = start(mode)
            run.step()
            self.assertEqual(bought(run), [(0, 'archer', ARCHER)])
            self.assertEqual(run.session.observe(1).stock, tuple(a-b for a, b in zip(STOCK, ARCHER)))
            self.assert_clean(run)
        self.assertEqual((notes(run)[0]['status'], notes(run)[0]['replanned']), ('held', True))
        run.step()
        self.assertEqual(notes(run)[1]['status'], 'none')

    def test_recording_the_reservation_changes_no_order(self):
        old, audit = (play(start(mode, game=LONG)[0], 200) for mode in ('old', 'audit'))
        self.assertEqual(old.session.checksum, audit.session.checksum)
        self.assertTrue(any(n['replanned'] for n in notes(audit)))

    def test_hold_pays_the_ram_first_on_both_seats_and_mirrors(self):
        mirrored = []
        for seat in (1, 2):
            for reverse in (False, True):
                with self.subTest(seat=seat, reverse=reverse):
                    run = play(start('hold', seat=seat, reverse=reverse, game=LONG)[0], 200)
                    self.assertEqual(bought(run, seat)[0][1:], ('ram', RAM))
                    self.assertFalse(any(n['replanned'] or n['breaches'] for n in notes(run, seat)))
                    # Several beats and decision windows passed before the wood arrived.
                    self.assertGreater(bought(run, seat)[0][0], 15*run.session.hz)
                    self.assert_clean(run, seat)
                    mirrored.append(bought(run, seat))
        self.assertEqual(mirrored[0], mirrored[1])
        self.assertEqual(mirrored[2], mirrored[3])

    def test_archers_return_once_the_ram_is_paid(self):
        run = play(start('hold', game=dict(LONG, stock=[0, 120, 120, 0]))[0], 200)
        items = [row[1] for row in bought(run)]
        self.assertEqual(items[0], 'ram')
        self.assertIn('archer', items)
        self.assertEqual({n['status'] for n in notes(run)} & {'held', 'ordered', 'none'}, {'held', 'ordered', 'none'})
        self.assert_clean(run)

    def test_paid_production_is_never_touched(self):
        run, _ = start('hold', game=dict(LONG, stock=[0, 185, 120, 0]))
        run.step()
        self.assertEqual(sorted(row[1] for row in bought(run)), ['archer', 'ram'])
        play(run, 90)
        first = [j for j in run.ledger.jobs if j['owner'] == 1 and j['paid'] == 0]
        self.assertTrue(all(j['completed'] is not None for j in first))
        self.assert_clean(run)

    def test_forks_and_replays_agree(self):
        for mode in ('hold', 'audit', 'push', 'threat'):
            with self.subTest(mode):
                run, bindings = start(mode, game=LONG)
                play(run, 40)
                fork, other = run.fork(), Runner.restore(run.snapshot(), bindings)
                for r in (run, fork, other):
                    play(r, 120)
                self.assertEqual(run.snapshot(), fork.snapshot())
                self.assertEqual(run.snapshot(), other.snapshot())
                self.assertEqual(run.ledger.rows, other.ledger.rows)

    def test_interventions_see_the_same_reservation(self):
        run, _ = start('audit', game=LONG)
        rows = intervene(run, 1, [0, FULL], until=60)
        self.assertEqual([r['action'] for r in rows], [0, FULL])
        self.assertEqual(len({r['final'] for r in rows}), 2)
        held, _ = start('hold', game=LONG)
        with self.assertRaisesRegex(ValueError, 'distinct legal'):
            intervene(held, 1, [0, FULL], until=60)
        with self.assertRaisesRegex(ValueError, 'illegal intervention'):
            held.step({1: FULL})


@SIM
class PaceGames(unittest.TestCase):
    """The second ram of PR 53's review: one ram, no escort, and a learner that may order rams."""
    def rams(self, run, seat):
        return [row for row in bought(run, seat) if row[1] == 'ram']

    def replayed(self, run, bindings):
        other = Runner.restore(run.snapshot(), bindings)
        self.assertEqual((other.ledger.rows, other.ledger.jobs), (run.ledger.rows, run.ledger.jobs))
        self.assertEqual(other.session.checksum, run.session.checksum)

    def test_no_seat_or_mirror_pays_a_deferred_ram(self):
        for seat in (1, 2):
            for reverse in (False, True):
                for extras in (('ram',), None):
                    with self.subTest(seat=seat, reverse=reverse, extras=extras):
                        run, bindings = second('strict', seat=seat, reverse=reverse, extras=extras)
                        if extras:
                            with self.assertRaisesRegex(ValueError, 'illegal intervention'):
                                run.fork().step({seat: EXTRA})
                        run.step({seat: 0})
                        note = notes(run, seat)[0]
                        self.assertEqual((len(note['deferred']), note['replanned'], note['pace']['status']),
                                         (1, False, 'closed'))
                        self.assertEqual(self.rams(run, seat), [])
                        self.replayed(run, bindings)

    def test_legitimate_second_rams_are_paid(self):
        """No plan, no escorts asked and escorts present: the bottom's own ram. Audit: an admitted change."""
        for mode, knights, action in (('old', 0, 0), ('hold', 0, 0), ('strict', 4, 0), ('threat', 0, 0),
                                      ('free', 0, EXTRA)):
            for seat in (1, 2):
                for reverse in (False, True):
                    with self.subTest(mode=mode, seat=seat, reverse=reverse):
                        run, bindings = second(mode, knights=knights, seat=seat, reverse=reverse)
                        run.step({seat: action})
                        self.assertEqual(self.rams(run, seat), [(0, 'ram', RAM)])
                        if mode != 'old':
                            note = notes(run, seat)[0]
                            self.assertEqual((note['replanned'], len(note['deferred'])), (action != 0,)*2)
                        self.replayed(run, bindings)

    def test_a_learner_that_always_wants_rams_never_exceeds_the_quota(self):
        """Decision beats, refills and extra orders of a whole game, against the recorded quota."""
        for mode in ('strict', 'threat'):
            with self.subTest(mode):
                run, bindings = second(mode, game=dict(limit_s=240, stock=[200, 800, 600, 0]))
                while not run.session.done:
                    due = 1 in run.session.active and run.session.tick >= run.next_tick[1]
                    run.step({1: EXTRA} if due and EXTRA in run.preview(1)['orders'] else None)
                rows = [r for r in run.ledger.rows if r['seat'] == 1]
                if mode == 'strict':  # the other pace may never see a reason to wait
                    self.assertIn('closed', {r['siege']['pace']['status'] for r in rows})
                for r in rows:
                    ordered = sum(o['verb'] == 'train' and o['item'] == 'ram' for o in r['issued'])
                    quota = r['siege']['pace']['quota']
                    self.assertTrue(quota is None or ordered <= quota, r['siege'])
                    self.assertFalse(r['siege']['replanned'])
                used = course.permits(rows, run.ledger.jobs, lambda k: k == 'ram')
                self.assertEqual((used['over_quota'], used['stale']), (0, 0), used)
                self.assertTrue(all(j['cancelled'] is None for j in run.ledger.jobs if j['owner'] == 1))
                self.replayed(run, bindings)


@SIM
class QueueGames(unittest.TestCase):
    """The permit of 'threat' while real workshops are paid, cancelled, finished and torn down.

    Each beat is Stack.propose, Menu, World.issue and 3 game seconds. The World's own payment
    events are the oracle. The seat never sees them.
    """
    def opened(self, seat, reverse):
        """The old workshop gets its ram first, outside the plan. The wait for the next one follows."""
        from sim.model import Order
        yard = Yard(seat, reverse)
        row = yard.beat(extra=(Order(yard.old.id, 'train', item='ram'),))
        self.assertEqual((row['gate'].status, row['paid']), ('closed', [yard.old.id]))
        return yard

    def due(self, yard):
        gate = yard.beats[-1]['gate']
        return len(yard.beats) > 1 and gate.until is not None and yard.world.tick >= gate.until

    def until_due(self, yard):
        for _ in range(20):
            if self.due(yard):
                return
            row = yard.beat()
            self.assertEqual((row['gate'].status, row['paid']), ('closed', []), row['tick'])
        self.fail('the wait never ended')

    def check(self, yard):
        """Every payment ends the wait before it, nothing else does, and no quota is exceeded."""
        for before, row in zip(yard.beats, yard.beats[1:]):
            self.assertEqual(row['gate'].news, 'paid' if before['paid'] else '', row['tick'])
            quota = row['gate'].quota
            self.assertTrue(quota is None or len(row['paid']) <= quota, row['tick'])
            self.assertFalse(row['refused'], row['tick'])
        last = None
        for row in yard.beats:
            if row['paid']:
                if row['gate'].status == 'expired' and last is not None:
                    self.assertGreater(row['gate'].until, last)
                last = row['tick']

    def scenes(self):
        for seat in (1, 2):
            for reverse in (False, True):
                with self.subTest(seat=seat, reverse=reverse):
                    yield self.opened(seat, reverse)

    def test_a_lost_queue_does_not_hide_the_new_payment(self):
        """The reported fault. The control differs only in that the old workshop survives."""
        for yard in self.scenes():
            self.until_due(yard)
            control = deepcopy(yard)
            for game, orders, queued in ((yard, yard.raze(), 1), (control, (), 2)):
                row = game.beat(enemy=orders)
                self.assertEqual((row['gate'].status, len(row['paid'])), ('expired', 1))
                self.assertNotEqual(row['paid'], [game.old.id])
                self.assertEqual(game.old.id in game.world.units, queued == 2)
                row = game.beat()
                self.assertEqual((row['gate'].status, row['gate'].quota, row['gate'].queued, row['paid'], row['offered']),
                                 ('closed', 0, queued, [], False))
                self.assertGreater(row['gate'].until, row['tick'])
                self.until_due(game)
                row = game.beat()
                self.assertEqual((row['gate'].status, len(row['paid'])), ('expired', 1))
                for _ in range(10):  # both paid rams are finished in the meantime
                    game.beat()
                self.check(game)

    def test_a_loss_or_a_refund_alone_leaves_the_wait(self):
        from sim.model import Order
        for how, event in (('raze', 'interrupted'), ('cancel', 'cancelled')):
            for yard in self.scenes():
                yard.beat()
                until = yard.beats[-1]['gate'].until
                if how == 'raze':
                    row = yard.beat(enemy=yard.raze())
                else:
                    row = yard.beat(extra=(Order(yard.old.id, 'cancel'),))
                self.assertIn((event, yard.old.id), [(e['event'], e['actor']) for e in row['events']])
                self.until_due(yard)
                self.assertEqual({r['gate'].until for r in yard.beats[1:]}, {until})
                self.assertEqual(len(yard.beat()['paid']), 1)
                self.assertEqual(yard.beat()['gate'].status, 'closed')
                self.check(yard)

    def test_a_copied_seat_continues_with_the_same_permit(self):
        for yard in self.scenes():
            self.until_due(yard)
            yard.beat(enemy=yard.raze())
            other = deepcopy(yard)
            for game in (yard, other):
                for _ in range(10):
                    game.beat()
            self.assertEqual(yard.beats, other.beats)
            self.assertEqual(memory.controller(yard.base), memory.controller(other.base))
            self.assertEqual(yard.world.checksum(), other.world.checksum())


@SIM
class PushGames(unittest.TestCase):
    def test_an_escorted_ram_reaches_a_real_building(self):
        run, _ = start('push', game=LONG, units=[['ram', 4.5, -3.5], ['knight', 4.5, -5.5], ['knight', 3.5, -5.5]])
        play(run, LONG['limit_s'])
        self.assertTrue(run.session.done)
        facts = course.measure(run, 1, dict(beats=0, escorted=0, idle=0))
        self.assertTrue(any(n['escorts'] for n in notes(run)))
        self.assertGreater(facts['ram_damage'], 0)
        self.assertFalse([k for k in facts['rejected'] if k.startswith('ram/')])
        self.assertEqual(facts['natural'], facts['status'] in ('win', 'draw'))
        self.assertEqual(facts['target'] == 'unresolved', facts['status'] == 'timeout')


@SIM
class ProofGames(unittest.TestCase):
    def test_a_real_pair_is_proved_and_explained(self):
        """The first pair of this engine's course cut to 60 seconds: played, archived, replayed, explained, reported."""
        plan = running_course(course)
        plan['case']['game']['limit_s'] = 60
        jobs = course.schedule(plan)[:2]
        with TemporaryDirectory() as out, patch.object(course, 'use_engine'):
            names = [course._task(('x', plan, out, j, True)) for j in jobs]
            got = course.collect(plan, jobs, out)
            self.assertNotIn(None, names, got['failed'])
            self.assertEqual((got['verified'], got['proofs'], got['failed']),
                             (2, dict(legacy=0, rejected=[], unproven=0), []))
            self.assertEqual((got['precheck']['all_replayed'], got['precheck']['natural_endings']), (True, False))
            # The report lists games in file order, which is a digest order. Find each one by its task.
            task = ('seed', 'opponent', 'reverse', 'seat', 'subject')
            found = {tuple(g[k] for k in task): g for g in got['undecided']['games']}
            self.assertEqual((len(got['undecided']['games']), set(found)),
                             (len(jobs), {tuple(j[k] for k in task) for j in jobs}))
            for j in jobs:
                g = found[tuple(j[k] for k in task)]
                # Too short for either window. The facts are there, a cause is not claimed.
                self.assertEqual((g['cause'], g['missing']),
                                 ('insufficient-evidence', ['history-under-300s', 'history-under-600s']))
                for seat in g['seats'].values():
                    window = seat['windows']['600']
                    self.assertEqual(window['unexplained'], [0]*4)
                    self.assertGreater(sum(window['delivered']), 0)
                    self.assertGreater(window['orders']['accepted'], 0)
                    self.assertNotEqual(seat['paid_queue'], 'unknown')
            first, second = (Path(out)/'verified'/n for n in names)
            second.unlink()
            self.assertFalse(course.collect(plan, jobs, out)['precheck']['all_replayed'])
            copyfile(first, second)
            got = course.collect(plan, jobs, out)
            self.assertEqual((got['precheck']['all_replayed'], got['verified'], len(got['proofs']['rejected'])),
                             (False, 1, 1))

    def test_real_old_receipts_are_upgraded_and_wrong_endings_are_not(self):
        """The reported fault on two real timeouts, then the upgrade from the same recordings."""
        plan = running_course(course)
        plan['case']['game']['limit_s'] = 60
        jobs = course.schedule(plan)[:2]
        with TemporaryDirectory() as tmp, patch.object(course, 'use_engine'):
            good, bad = Path(tmp)/'good', Path(tmp)/'bad'
            def run(out, verify):
                return [course._task(('x', plan, str(out), j, verify)) for j in jobs]
            names = run(good, False)
            self.assertNotIn(None, names)
            with patch.object(course, 'play') as again:
                self.assertEqual(run(good, False), names)  # resumed, not played again
                self.assertFalse(again.called)
            for n in names:
                row = course.archive.read(good/'games'/n)
                self.assertEqual((row['result']['target'], row['result']['natural']), ('unresolved', False))
                win = dict(row['result'], target='win', status='win', natural=True, winners=[row['job']['seat']])
                course.archive.write(bad/'games'/n, dict(row, result=win))
                for out in (good, bad):
                    course.archive.write(out/'verified'/n, dict(game=row['hash'], job=row['job']))
            before = {p: p.read_bytes() for p in Path(tmp).rglob('*.gz')}
            for out in (good, bad):
                got = course.collect(plan, jobs, out)
                self.assertEqual((got['verified'], got['proofs']), (0, dict(legacy=2, rejected=[], unproven=2)))
                self.assertFalse(any(got['precheck'][k] for k in ('all_replayed', 'natural_endings', 'passed')))
            with patch.object(course, 'play') as again:
                self.assertEqual((run(good, True), run(bad, True)), (names, [None, None]))
                self.assertFalse(again.called)
            self.assertEqual({p: p.read_bytes() for p in before}, before)
            got = course.collect(plan, jobs, good)
            self.assertEqual((got['verified'], got['proofs'], got['failed']),
                             (2, dict(legacy=2, rejected=[], unproven=0), []))
            self.assertEqual([got['precheck'][k] for k in ('all_replayed', 'natural_endings', 'passed')],
                             [True, False, False])
            self.assertEqual((len(got['undecided']['games']), got['training_eligible']), (2, False))
            got = course.collect(plan, jobs, bad)
            self.assertEqual((got['verified'], got['proofs']['legacy'], len(got['failed'])), (0, 2, 2))
            self.assertTrue(all('recorded result' in f['reason'] for f in got['failed']))


if __name__ == '__main__':
    unittest.main()

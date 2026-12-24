"""Real short games of the reported opening. Needs a simulator, plays about 200 game seconds each.

    PYTHONPATH="$ENGINE:$PWD:$PWD/tests" python -P -B -m unittest -v test_loop_siege_sim
"""
import unittest

from loop_cases import SIM
from siege_cases import ARCHER, FULL, RAM, STOCK, course_tool, start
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
        for mode in ('hold', 'audit', 'push'):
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


if __name__ == '__main__':
    unittest.main()

"""What an order really cost, followed to its refund, completion or loss. Real simulator events only."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from loop_cases import SIM
import loop_refunds
from training.loop import comparison
from training.loop import sim_evidence as bridge
from training.loop.trace import Payments

ENGINE = os.environ.get('AOE2_SIM_EVIDENCE_ROOT')
BOOT = ("import sys; from pathlib import Path; engine, bot, out = sys.argv[1:]; "
        "sys.path[:0] = [engine, bot]; sys.path.append(bot+'/tests'); "
        "import loop_refunds; loop_refunds.record(Path(out))")
HOUSE, ARCHER = [0, 25, 0, 0], [0, 25, 45, 0]


def judge(test, case, facts):
    """The same verdict on every engine revision."""
    found = facts['comparison']
    test.assertEqual((facts['charged'], facts['paid']), ([1, 2], [0, 1]))
    test.assertEqual((facts['targets'], len(set(facts['finals']))), (['win', 'win'], 2))
    if case == 'refunded':
        test.assertEqual((found['status'], found['actions'], facts['samples']), ('refused', [], 0))
        test.assertEqual(found['refused'], {k: 'refunded-payment' for k in ('0', '2')})
        test.assertEqual(facts['notes'], [['refunded-payment']]*2)
    else:
        test.assertEqual((found['status'], found['actions'], facts['samples']), ('comparable', [0, 2], 2))
        test.assertEqual((found['refused'], facts['notes']), ({}, [[], []]))


@SIM
class BundledTests(unittest.TestCase):
    def test_a_refunded_house_is_no_comparison(self):
        """An unrefunded, a finished and a too late cancelled house all stay comparable."""
        for case in loop_refunds.CASES:
            with self.subTest(case):
                run, rows = loop_refunds.fork(case)
                judge(self, case, loop_refunds.judged(run, rows))
                # The narrower production ledger and its identity do not learn about houses.
                self.assertEqual({j['verb'] for r in rows for j in run.ledger.jobs}, set())

    def test_every_debit_and_its_end(self):
        world, events, turns = loop_refunds.ledger_world()
        first, second, third = loop_refunds.attributed(events, turns)
        self.assertEqual([c[1] for c in first[:5]], [['refund'], ['lost'], ['completed'], ['refund'], ['completed']])
        self.assertEqual([c[0] for c in first[:3]], [HOUSE]*3)
        self.assertEqual(first[3][0], first[4][0])
        # A part of the work was done, so less than the price came back. It is still a refund.
        self.assertLess(first[3][2][1][1], first[3][0][1])

    def test_unexplained_changes_are_unknown(self):
        def event(kind, actor, **values):
            return dict(values, event=kind, actor=actor, tick=0)
        debit = event('queued', 5, item='archer', cost=ARCHER)
        done = event('accepted', 5, owner=1, verb='train', item='archer')
        rows = [dict(tick=0, seat=1, issued=[dict(actor=5, verb='train', item='archer')])]
        queue = [SimpleNamespace(own=[SimpleNamespace(id=5, queue=['job'])])]

        def status(events, views=queue):
            tracker = Payments()
            (charge,), = tracker.attribute(rows, events, views)
            return charge['status']
        self.assertEqual(status([debit, done]), 'paid')
        for name, events in dict(
                unpaid=[done], twice=[debit, debit, done], another=[dict(debit, item='scout'), done],
                other_actor=[dict(debit, actor=6), done], silent=[debit],
                refused_but_charged=[debit, dict(done, event='rejected')]).items():
            with self.subTest(name):
                self.assertEqual(status(events), 'unknown')
        # The producer shows another queue than the events explain, so no later refund could be placed.
        self.assertEqual(status([debit, done], [SimpleNamespace(own=[SimpleNamespace(id=5, queue=[])])]), 'unknown')
        notes = comparison.turns([dict(rows[0], receipts=[dict(accepted=True)])], [[dict(status='unknown')]], 0)
        self.assertEqual((notes[0][2], notes[0][3]), (comparison.NOTHING, ['unpriced-order']))
        repair = [event('accepted', 5, owner=1, verb='repair', item='')]
        rows[0]['issued'] = [dict(actor=5, verb='repair', item='')]
        self.assertEqual(status(repair), 'unknown')


@unittest.skipUnless(ENGINE and find_spec('sim') is not None, 'needs the pinned public AOE2_sim checkout')
class PinnedTests(unittest.TestCase):
    """The same games on the external engine, next to its own replay and fork verdict."""
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        engine = bridge._engine(Path(ENGINE).resolve())
        done = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', BOOT, str(engine), str(bridge.PROJECT),
                               folder.name], cwd=engine, capture_output=True, text=True, timeout=300)
        if done.returncode:
            raise RuntimeError(done.stderr)
        cls.facts = json.loads((Path(folder.name)/'facts.json').read_text(encoding='utf8'))

    def test_both_sides_give_one_verdict(self):
        self.assertEqual(self.facts['engine'], bridge.ENGINE_KERNEL)
        for case, facts in self.facts['cases'].items():
            with self.subTest(case):
                judge(self, case, facts)
                self.assertEqual(facts['reasons'], ['last_standing']*2)
                self.assertEqual([[p[0] for p in arm] for arm in facts['payments']], [[HOUSE], [HOUSE, ARCHER]])
                refunds = [arm[0][2] for arm in facts['payments']]
                self.assertEqual('payment_refunded' in facts['refusals'], case == 'refunded')
                if case == 'refunded':
                    self.assertEqual(refunds, [[2, [0, 24, 0, 0]]]*2)
                else:
                    self.assertEqual((facts['refusals'], refunds), ([], [None, None]))
                if case in ('finished', 'late'):
                    self.assertEqual([arm[0][1] for arm in facts['payments']], [['completed']]*2)

    def test_the_two_trackers_agree_on_every_debit(self):
        self.assertEqual(self.facts['world']['bot'], self.facts['world']['engine'])
        ends = {str(c[1]) for batch in self.facts['world']['bot'] for c in batch if isinstance(c, list)}
        self.assertEqual(ends, {str(k) for k in (['refund'], ['completed'], ['lost'], [])})


if __name__ == '__main__':
    unittest.main()

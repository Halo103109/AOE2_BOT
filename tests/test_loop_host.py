"""Synthetic PER+XS seat only. Real packages are never opened by the tests."""
from importlib.util import find_spec
import unittest
from loop_cases import simulator_available

from training.loop import games
from training.loop.runner import Runner
from training.loop.teachers import inspect


@unittest.skipUnless(simulator_available() and find_spec('sim.per.host_controller'),
                     'requires AOE2_sim with expanded script host')
class HostTest(unittest.TestCase):
    def test_xs_goal_to_per_order_and_memory_restore(self):
        from training.loop.pool import Pool, builtin
        files = {
            'ai/local.per': b'(include "seat") (defrule (true) => (xs-script-call "Select") (disable-self))'
                            b'(defrule (goal 12 42) => (train villager) (disable-self))',
            'xs/seat.xs': b'void Select() { xsSetGoal(12, 42); }',
        }
        probe, report = inspect({'example': (files, 'ai/local.per')})
        self.assertEqual((report['matches'], report['scans']), (0, 0))
        self.assertFalse(report['samples']['example']['training_eligible'])
        self.assertEqual(report['samples']['example']['xs_functions'], 1)
        pool = Pool({**builtin(), **probe.entries}, hosts=probe.hosts)
        case = dict(name='tiny', game=dict(teams=[1, 2], limit_s=6), lineup=['@', '?'])
        job = next(games.schedule([case], games.allocate(12, dict(dev=1), 'c')['dev'],
                                  ['example'], ['rule'], salt='c', split='dev', stage='probe'))
        with self.assertRaisesRegex(ValueError, 'diagnostic'):
            games.setup(pool, job)
        with self.assertRaisesRegex(ValueError, 'diagnostics'):
            games.play(pool, job, tasks=['value'], source='diagnostic')
        r, bindings = games.setup(pool, job, source='diagnostic')
        r.step()
        guest = r.agents[1][0]
        self.assertEqual(guest.agent.goals[12], 42)
        self.assertEqual(guest.report()['xs_calls'], 1)
        self.assertFalse(guest.report()['approximate'])
        self.assertEqual(r.ledger.jobs[0]['item'], 'villager')
        self.assertTrue(r.ledger.jobs[0]['accepted'])
        self.assertIsNotNone(r.ledger.jobs[0]['paid'])
        replay = Runner.restore(r.snapshot(), bindings)
        self.assertEqual(r.snapshot(), replay.snapshot())
        self.assertEqual(r.step(), replay.step())
        self.assertEqual(r.snapshot(), replay.snapshot())
        guest = r.agents[1][0]
        guest.agent.state.xs.arrays.append([911])
        with self.assertRaisesRegex(ValueError, 'incomplete restoration'):
            Runner.restore(r.snapshot(), bindings)

    def test_unimplemented_command_retained_as_gap(self):
        source = {'ai/study.per': b'(defrule (true) => (missing-action 1))'}
        _, report = inspect({'example': (source, 'ai/study.per')})
        self.assertEqual(report['samples']['example']['unresolved_sites'], 1)
        self.assertFalse(report['samples']['example']['training_eligible'])


if __name__ == '__main__':
    unittest.main()

"""Fast tests. Integration uses the separate engine via training.economy.batch."""
from copy import deepcopy
import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from training.economy import arena, batch, collect, labels, policy, trials


def unit(kind, queue=()):
    return SimpleNamespace(kind=kind, finished=True, queue=queue)


def view(n=3, age=1, queue=(), t=0):
    own = [unit('villager') for _ in range(n)] + [unit('town_center', queue)]
    return SimpleNamespace(own=own, age=age, pop=n+1, limit=n+4, tick=t*2, hz=2,
                           stock=(200, 150, 0, 0))


class EconomicTrials(unittest.TestCase):
    def test_transition_and_normalized_menu(self):
        for i, v in enumerate([view(), view(12), view(21, queue=('feudal',)), view(22, 2), view(30, 2)]):
            phase, x = policy.state(v)
            self.assertEqual(phase, i)
            self.assertEqual(len(x), len(policy.FEATURES))
            self.assertEqual(sum(x[:5]), 1)
            self.assertEqual(len(policy.MENU[i]), 5)
            for act in policy.MENU[i]:
                self.assertEqual(sum(act), 100)
                self.assertGreaterEqual(min(act), 0)
            for old in (None, [(1, 5, (90, 10, 0, 0)), (2, 28, (30, 36, 24, 10))]):
                y = labels.target(i, x, old)
                self.assertTrue(isclose(sum(y), 1))
                self.assertGreater(min(y), 0)

    def test_clock_and_no_leak_to_other_seats(self):
        book = dict(labor=[[72, 28, 0, 0], [26, 49, 25, 0], [40, 32, 24, 4]])
        old = deepcopy(book)
        gov = SimpleNamespace(book=book)
        p = policy.Labor(gov, 'B')
        p.opening = lambda v: gov.book['labor'][v.age-1]
        self.assertEqual(p(view()), book['labor'][0])
        p(view(t=89))
        p(view(t=90))
        p(view(14, t=91))
        self.assertEqual(p(view(21, queue=('feudal',), t=92)), list(policy.PROMOTION[0]))
        self.assertEqual(p(view(40, age=3, t=94)), book['labor'][2])
        self.assertEqual([r['t'] for r in p.log], [0, 90, 91, 92])
        self.assertIs(gov.book, book)
        self.assertEqual(gov.book, old)

    def test_restores_on_error_and_arbitrary_teams(self):
        book = dict(labor=[[0]*4]*4)
        p = policy.Labor(SimpleNamespace(book=book), 'A')
        def fail(v):
            raise RuntimeError
        p.opening = fail
        with self.assertRaises(RuntimeError):
            p(view())
        self.assertIs(p.gov.book, book)
        j = arena.game(299, 3, 'B', teams=(1, 1, 2))
        self.assertEqual(j['strategies'], ['boom', 'boom', 'balanced'])
        self.assertEqual(len(trials.development('A')), 32)

    def test_schedule_and_inference(self):
        first, more = list(collect.collect()), list(collect.collect(800148, 800356))
        self.assertEqual(len(first)+len(more), 1024)
        self.assertEqual(len({j['seed'] for j in first+more}), 256)
        self.assertFalse({j['seed'] for j in batch.pilot()} & {j['seed'] for j in first+more})
        self.assertEqual(policy.forward(first[1]['model'], policy.state(view())[1]), [.2]*5)
        with self.assertRaises(ValueError):
            policy.forward(first[1]['model'], [1, 0])

    def test_immutable_results_and_corrupt_inputs(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'plan.json'
            batch.save(p, dict(foo=1))
            batch.save(p, dict(foo=1))
            with self.assertRaises(ValueError):
                batch.save(p, dict(foo=2))
            with self.assertRaises(ValueError):
                labels.allocations(p)
            self.assertEqual(json.loads(p.read_bytes()), dict(foo=1))

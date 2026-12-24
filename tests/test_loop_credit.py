"""Terminal credit and censoring limits on hand-written trajectories. No fit or match."""
from importlib.util import find_spec
from random import Random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import loop_cases
from loop_cases import ENGINE, REFERENCE, executed
from training.loop import data
from training.loop.predict import N as ACTION_COUNT, STATE
from training.loop.protocol import digest
from training.loop.representation import CHANNELS, GRID, SCHEMA_ID, TABLES
from training.loop.rewards import terminal
from training.loop.splits import partition

SALT = 'credit'
ACTOR = digest('synthetic-actor')
HZ, PERIOD = 2, 15
MASK = [k < 2 for k in range(ACTION_COUNT)]
X = [0.]*(STATE-1)+[1.]
FAMILIES = [name for name in (f'credit-{i}' for i in range(200)) if partition(name, SALT) == 'train'][:10]


def seat_state():
    def blank(table):
        return [[0.]*len(table.columns), ['']*len(table.tags)]
    rows = dict(context=1, history=1, options=sum(MASK))
    return dict(schema=SCHEMA_ID, choices=[k for k, ok in enumerate(MASK) if ok],
                tables={k: [blank(t) for _ in range(rows.get(k, 0))] for k, t in TABLES.items()},
                map=[[0.]*GRID**2 for _ in CHANNELS])


def played(target, critics, *, number=0, family=None, seed=None, split='train'):
    """A finished seat trajectory with chosen critic outputs and a chosen ending."""
    family = FAMILIES[number] if family is None else family
    seed = number if seed is None else seed
    match = digest(['match', number])
    config = dict(kind='network', sha256=ACTOR, sample=True)
    decisions = [dict(id=digest([match, i]), tick=i*PERIOD*HZ, hz=HZ, counter=i, seat=1, x=X,
                      state=seat_state(), mask=MASK, expert=1, action=1, suggested=1, probability=.5,
                      outputs=dict(pi=[.5, .5]+[0.]*(ACTION_COUNT-2), critic=v), behavior=ACTOR,
                      permission='accepted', forced=False, match=match, family=family, seed=seed,
                      split=split, source='synthetic') for i, v in enumerate(critics)]
    return SimpleNamespace(
        session=SimpleNamespace(done=True, tick=len(critics)*PERIOD*HZ), error=None, intervened=False,
        players={1: config}, decisions=decisions, match=match, family=family, seed=seed,
        partition=split, source='synthetic', label=lambda seat: target,
        ending='timeout' if target == 'unresolved' else 'conquest',
        _header=lambda: dict(match=match), snapshot=lambda: dict(sha256=digest([match, target])))


def siblings(target, number):
    """Two complete or jointly censored branches from the same recorded start."""
    parent, tick = digest(['match', number]), 60
    rows = []
    for action, result in ((0, 'loss'), (1, target)):
        match = digest([parent, tick, [(1, action)]])
        rows.append(dict(start=digest(['start', number]), tick=tick, seat=1, family=FAMILIES[number],
                         seed=number, parent=parent, match=match, source='synthetic', split='train',
                         action=action, target=result, score=terminal(result), x=X, state=seat_state(),
                         mask=MASK, stop=tick+30, decision=digest([match, 0]), expert=1, suggested=1,
                         continuation=digest('rule'), order_digest=digest(['order', action]),
                         final=digest([match, result])))
        rows[-1]['execution'] = executed(rows[-1])
    return rows


def recorded(task, unresolved):
    """Ten independent openings of which the first few have no natural ending."""
    targets = ['unresolved']*unresolved+[('win', 'loss')[i % 2] for i in range(10-unresolved)]
    behavior = ACTOR if task == 'ppo' else None
    episodes = [siblings(t, i) if task == 'q' else
                data.episode(played(t, [.1, -.2, .3], number=i), 1, task, behavior=behavior, lam=1.)
                for i, t in enumerate(targets)]
    return data.dataset(task, episodes=episodes, reference=REFERENCE, engine=ENGINE, salt=SALT,
                        split='train', behavior=behavior)


class TerminalCreditTests(unittest.TestCase):
    """At gamma = lambda = 1 a 45 minute match credits every decision with its ending."""
    count = 180

    def targets(self, ending, critics, lam=1.):
        rows, audit = data.episode(played(ending, critics), 1, 'ppo', behavior=ACTOR, gamma=1., lam=lam)
        self.assertEqual((len(rows), audit['gamma'], audit['lam']), (len(critics), 1., lam))
        return rows

    def critics(self):
        rng = Random(7)
        return dict(zero=[0.]*self.count, noise=[rng.gauss(0, 1) for _ in range(self.count)],
                    ramp=[3-i/20 for i in range(self.count)])

    def test_flipping_the_ending_moves_every_decision(self):
        for name, critics in self.critics().items():
            with self.subTest(critic=name):
                win, loss = (self.targets(end, critics) for end in ('win', 'loss'))
                for a, b in zip(win, loss, strict=True):
                    self.assertAlmostEqual(a['advantage']-b['advantage'], 2.)

    def test_short_trace_would_hide_the_ending_from_early_production(self):
        # Decision 52 is second 780, the first planned intervention probe.
        critics = [0.]*self.count
        win, loss = (self.targets(end, critics, lam=.95) for end in ('win', 'loss'))
        self.assertLess(win[52]['advantage']-loss[52]['advantage'], .01)
        self.assertAlmostEqual(win[-1]['advantage']-loss[-1]['advantage'], 2.)

    def test_returns_ignore_the_initial_critic(self):
        for ending, score in (('win', 1.), ('draw', 0.), ('loss', -1.)):
            for name, critics in self.critics().items():
                with self.subTest(ending=ending, critic=name):
                    for v, row in zip(critics, self.targets(ending, critics), strict=True):
                        self.assertAlmostEqual(row['return'], score)
                        self.assertAlmostEqual(row['advantage'], score-v)


@unittest.skipUnless(find_spec('torch'), 'install torch to test the offline learner')
class CoverageTests(unittest.TestCase):
    def prepare(self, task, unresolved, **options):
        from training.loop import learner
        ds = recorded(task, unresolved)
        # Fixtures stay labelled synthetic, which fitting refuses. Supply their
        # genuine audit counts and exercise only the later preparation checks.
        counts = data.validate(ds)
        self.assertEqual((counts['source'], counts['episodes'], counts['censored']),
                         ('synthetic', 10, unresolved))
        settings = learner.Fit(epochs=1, batch=8, seed=0, max_censored=.1, **options)
        with patch.object(learner, 'validate_data', return_value=counts):
            return learner.prepare(ds, settings, games=loop_cases.played(ds) if task == 'q' else None)

    def test_imitation_records_but_does_not_require_endings(self):
        for unresolved in (2, 10):
            with self.subTest(unresolved=unresolved):
                counts = self.prepare('clone', unresolved)
                self.assertEqual((counts['censored'], counts['episodes']), (unresolved, 10))

    def test_outcome_tasks_refuse_twenty_percent_unresolved(self):
        for task in ('value', 'q', 'ppo'):
            with self.subTest(task=task), self.assertRaisesRegex(ValueError, 'terminal coverage'):
                self.prepare(task, 2)

    def test_the_limit_itself_is_unchanged(self):
        for task in ('value', 'q'):
            with self.subTest(task=task):
                self.assertEqual(self.prepare(task, 1)['censored'], 1)
        # PPO passes the same limit and reaches its separate lineage check.
        with self.assertRaisesRegex(ValueError, 'imitation lineage'):
            self.prepare('ppo', 1)

    def test_imitation_still_needs_independent_openings(self):
        with self.assertRaisesRegex(ValueError, 'independent openings'):
            self.prepare('clone', 2, min_families=11)


if __name__ == '__main__':
    unittest.main()

"""Readiness checks for the pre-registered feudal pilot. Never train on fixtures."""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from loop_cases import ENGINE, SIM, declared
from test_loop_mandate import bindings, scene, start
from test_loop_study import fixture_plan, FixturesOnly
from training.loop import archive, games, response, study
from training.loop.protocol import digest

PLAN = Path(__file__).resolve().parents[1]/'experiments'/'learning'/'screen-pilot-v3.json'


@SIM
class Pilot(unittest.TestCase):
    def test_profile_and_openings(self):
        p = declared(study.load_plan(PLAN))  # the plan's own book, which this test does not pass
        self.assertEqual(p['settings']['lam'], 1)
        self.assertEqual(p['settings']['gamma'], 1)
        self.assertGreaterEqual(p['settings']['alternatives'], 5)
        self.assertTrue(p['settings']['extras']['combined'] and p['settings']['screen_probe'])
        self.assertIn('screen-pressure', p['known'])
        self.assertEqual(len(p['opening']['add']), 14)
        with self.assertRaisesRegex(ValueError, 'source profile'):
            study.Study(p)
        from sim.match import openings
        from sim.rules import Rules
        original = openings()
        original.setdefault('landscape', {'safe_radius': 6})
        saved = deepcopy(original)
        profile = Rules.load()
        p['opening'].update(book=digest(original), rules=profile.fingerprint)
        declared(p, original)
        with patch.object(Rules, 'from_dict', return_value=profile):
            live = study.Study(p, rules={'mock': True}, book=original)
            self.assertEqual(original, saved)
            self.assertEqual(live.book['start'], original['start']+p['opening']['add'])
            self.assertEqual(live.book['landscape']['safe_radius'], 8)
            self.assertNotEqual(live.profile['book'], p['opening']['book'])
            plan = live.describe()
            self.assertEqual(plan['schedule']['train'], 64)
            self.assertEqual(plan['schedule']['audit'], 256)
            self.assertFalse(plan['population']['held_out_opponents'])
            self.assertTrue(plan['challenge_population']['held_out_opponents'])
            self.assertFalse(set(plan['population']['opponents']) &
                             set(plan['challenge_population']['opponents']))
            p['opening']['add'][0][0] = 'bogus'
            with self.assertRaisesRegex(ValueError, 'invalid symmetric'):
                study.Study(p, rules={'mock': True}, book=original)

    def test_preview_reuses_games_without_publishing_partial_results(self):
        with TemporaryDirectory() as folder:
            ex = FixturesOnly(study.Study(fixture_plan()), folder)
            preview = ex.preview()
            root = ex.home/'reference'/'train'
            self.assertEqual(len(preview['games']), 2)
            self.assertEqual(len(archive.read(root/'schedule.json.gz')['jobs']), 4)
            self.assertFalse((root/'results.json.gz').exists())
            with patch.object(archive, 'play', wraps=archive.play) as play:
                self.assertEqual(preview, ex.preview())
                self.assertEqual(play.call_count, 0)
                ex._reference('train')
                self.assertEqual(play.call_count, 2)
            self.assertEqual(len(archive.read(root/'results.json.gz')), 4)
            self.assertFalse((ex.home/'validation').exists())

    def test_first_waiting_intent_has_separate_execution_evidence(self):
        pool = SimpleNamespace(engine=ENGINE, identity=ENGINE)
        for skip, expected in ((15, 'no-payment-difference'), (30, 'branched')):
            with self.subTest(skip):
                run = start(scene(limit=45))
                while run.session.time < skip:
                    run.step()
                self.assertTrue(response.intents(run.preview(1)))
                self.assertFalse(response.alternatives(run.preview(1)))
                with patch.object(games, 'setup', return_value=(run, bindings())):
                    result = games.play(pool, dict(seat=1, against=2), source='synthetic',
                                        tasks=['q'], screen_probe=True, alternatives=5)
                probe, = result['summary']['probes']
                self.assertFalse(probe['immediate'])
                self.assertEqual(probe['status'], expected)
                self.assertEqual(bool(result['inputs']['q']), expected == 'branched')
                self.assertEqual(probe['effect']['variants'] > 1, expected == 'branched')


@unittest.skipUnless(find_spec('torch'), 'requires torch')
class Attribution(unittest.TestCase):
    def test_constant_opponent_has_zero_even_with_unequal_weights(self):
        from training.loop.learner import InsufficientSupport, _normalized
        rows = [dict(match='easy', weight=4., advantage=1., value=0., target='win'),
                dict(match='hard-a', weight=2., advantage=-1., value=0., target='loss'),
                dict(match='hard-b', weight=1., advantage=1., value=0., target='win')]
        clean = deepcopy(rows)
        out = list(_normalized(rows, {'easy': 1., 'hard-a': 1., 'hard-b': -1.}))
        self.assertEqual(out[0]['advantage'], 0.)
        self.assertEqual(out[1]['advantage'], -out[2]['advantage'])
        self.assertAlmostEqual(sum(r['advantage']**2*r['weight'] for r in out), 7.)
        self.assertEqual(rows, clean)
        with self.assertRaises(InsufficientSupport):
            _normalized(rows, {r['match']: r['advantage'] for r in rows})
        with self.assertRaisesRegex(ValueError, 'baseline'):
            _normalized([dict(rows[0], value=1.)], {'easy': 1.})

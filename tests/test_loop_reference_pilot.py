"""The pilot collector on three-second synthetic matches, plus the real plan without playing it."""
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from loop_cases import SIM, siege_profile
from test_loop_reference import tree
from test_loop_study import FixturesOnly, fixture_plan
from training.loop import archive, engines, games, shards, stages, study
from training.loop.protocol import digest
from training.loop.splits import partition

PROJECT = Path(__file__).resolve().parents[1]
PLANS = PROJECT/'experiments/learning'
# v1 belongs to its original producer (tools/loop_source_replay.py), v2 to the current code.
PLAN, OLD = PLANS/'reference-pilot-v2.json', PLANS/'reference-pilot-v1.json'
_spec = spec_from_file_location('loop_reference_pilot', PROJECT/'tools'/'loop_reference_pilot.py')
tool = module_from_spec(_spec)
_spec.loader.exec_module(tool)


def seeds_of(plan):
    """Every opening a study or siege course names."""
    if plan['schema'] == study.SCHEMA:
        return {s for group in study.assignments(plan).values() for s in group}
    return {*plan.get('known', []), *games.allocate(
        plan['first_seed'], dict(train=plan['openings']), plan['salt'])['train']}


class PlanTests(unittest.TestCase):
    def test_schedule_is_sixty_four_games_on_openings_of_their_own(self):
        for path in (PLAN, OLD):
            with self.subTest(path.name):
                self.check(path)

    def check(self, chosen):
        plan = json.loads(chosen.read_bytes())
        openings = study.assignments(plan)
        jobs = tool._jobs(dict(plan=plan, openings=openings))
        self.assertEqual([sum(j['split'] == s for j in jobs) for s in tool.SPLITS], [32, 16, 16])
        self.assertEqual([(j['seed'], j['opponent'], j['reverse']) for j in jobs[:4]], [
            (openings['train'][0], o, r) for o in ('pressure', 'range-pressure') for r in (False, True)])
        self.assertEqual({j['actors'].count('rule') for j in jobs}, {1})
        for j in jobs:
            self.assertEqual(partition(j['family'], plan['salt']), j['split'])
        mine, others = seeds_of(plan), {}
        for path in sorted(PLANS.glob('*.json')):
            other = json.loads(path.read_bytes())
            if path != chosen and other['schema'].startswith(('ab.loop.study.', 'ab.loop.siege-course.')):
                others[path.name] = other
        self.assertLessEqual({'siege-course-v4.json', *(p.name for p in (PLAN, OLD) if p != chosen)}, set(others))
        for name, other in others.items():
            with self.subTest(name):
                self.assertTrue(mine.isdisjoint(seeds_of(other)))
                self.assertNotEqual(plan['salt'], other['salt'])

    def test_the_plan_changes_only_the_scale_of_the_reference_study(self):
        plan, base = (json.loads((PLANS/n).read_bytes()) for n in (PLAN.name, 'siege-hold-v2.json'))
        self.assertEqual({k for k in plan if plan[k] != base.get(k)},
                         {'purpose', 'name', 'salt', 'first_seed', 'families', 'policy'})
        self.assertEqual(plan['purpose'], study.PILOT)
        old = json.loads(OLD.read_bytes())
        self.assertEqual({k for k in plan if plan[k] != old.get(k)}, {'name', 'salt', 'first_seed'})


@SIM
class RealPlanTests(unittest.TestCase):
    def test_preview_plays_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as path:
            profile = siege_profile(Path(path))
            if engines.kernel() in engines.UNDECLARED:
                with self.assertRaisesRegex(ValueError, 'needs AOE2_sim a4d23fc2'):
                    tool.reference.build(PLAN, profile)
                return
            before = tree(Path(path))
            with patch.object(games, 'play', side_effect=AssertionError('must not play')):
                got = tool.preview(tool.reference.build(PLAN, profile))
            self.assertEqual((got['games'], got['by_split'], got['max_forks'], got['status']),
                             (64, dict(train=32, dev=16, calibration=16), 576, 'preview'))
            self.assertEqual(len(set(got['opponents'].values())), 2)
            self.assertEqual(tree(Path(path)), before)


@SIM
class CollectTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        plan = dict(fixture_plan(), purpose=study.PILOT)
        self.study = study.Study(plan)
        self.run = FixturesOnly(self.study, Path(temp.name)/'rl-loop')
        self.jobs = tool._jobs(self.study.frozen)

    def quiet(self, call, *args, **kwargs):
        with redirect_stdout(io.StringIO()):
            return call(*args, **kwargs)

    def test_stops_resumes_and_ends_like_the_main_command(self):
        with self.assertRaisesRegex(ValueError, 'freeze this pilot first'):
            tool.collect(self.run, 2)
        tool.freeze(self.run)
        first = tool.collect(self.run, 2)
        self.assertEqual((first['status'], first['total']['played'], first['total']['pending']),
                         ('partial', 2, len(self.jobs)-2))
        self.assertFalse((self.run.home/'reference/train/results.json.gz').exists())
        self.assertEqual({h['status'] for h in first['heads'].values()}, {'incomplete'})
        kept = tree(self.run.home)
        # Killed inside the third game: its evidence is on disk, its summary is not.
        write = archive.write

        def killed(path, value):
            if Path(path).name == 'recording.json.gz':
                raise KeyboardInterrupt
            return write(path, value)
        with patch.object(archive, 'write', killed), self.assertRaises(KeyboardInterrupt):
            tool.collect(self.run, 3)
        self.assertEqual(tool.report(self.run.home)['total']['played'], 2)
        played = []
        with patch.object(archive, 'play', side_effect=lambda pool, job, **k: played.append(job) or games.play(
                pool, job, **k)):
            last = tool.collect(self.run, len(self.jobs))
        self.assertEqual(played, self.jobs[2:])
        after = tree(self.run.home)
        self.assertEqual({k: after[k] for k in kept}, kept)
        self.assertEqual((last['status'], last['complete'], last['total']['failed']),
                         ('complete', list(tool.SPLITS), 0))
        # The ordinary command finds nothing left to do and changes no byte.
        self.run.reference()
        self.assertEqual(tree(self.run.home), after)
        self.assertEqual(tool.collect(self.run, 1), last)
        ds = self.run._dataset('dev', 'value')
        ds['audits'][0]['ending'] = 'conquest'
        with patch.object(shards, 'open_index', return_value=ds), \
                self.assertRaisesRegex(ValueError, 'terminal cause differs'):
            self.run._dataset('dev', 'value')

    def test_clock_games_repeats_and_empty_q_stay_visible(self):
        tool.freeze(self.run)
        got = tool.collect(self.run, len(self.jobs))
        n = len(self.jobs)
        self.assertEqual((got['total']['scheduled'], got['total']['natural'], got['total']['unresolved']), (n, 0, n))
        self.assertEqual(got['total']['endings'], {'timeout/timeout': n})
        self.assertEqual((got['total']['families'], got['total']['natural_families']), (6, 0))
        q = got['total']['q']
        self.assertEqual((q['comparable'], sum(q['other'].values())), (0, q['probes']))
        self.assertTrue(got['repeats']['same_subject_payments'])
        self.assertEqual(len(got['unresolved']), n)
        self.assertNotEqual(got['heads']['q']['status'], 'ready')
        self.assertNotEqual(got['heads']['value']['status'], 'ready')
        self.assertEqual((got['training_eligible'], got['sealed']['opened']), (False, False))
        row = got['games'][0]
        root = self.run.home/'reference/train/games'/row['source']['artifact']
        for name in ('evidence', 'recording'):
            archive.read(root/f'{name}.json.gz', row['source'][name])

    def test_a_failure_keeps_its_place_and_blocks_only_its_partition(self):
        tool.freeze(self.run)
        bad = self.jobs[1]

        def play(pool, job, **settings):
            if job == bad:
                raise RuntimeError('engine fault')
            return games.play(pool, job, **settings)
        with patch.object(archive, 'play', side_effect=play) as calls:
            got = self.quiet(tool.collect, self.run, len(self.jobs))
            again = self.quiet(tool.collect, self.run, len(self.jobs))
            self.assertEqual(calls.call_count, len(self.jobs))  # a failure is not retried silently
        self.assertEqual(got, again)
        self.assertEqual((got['total']['failed'], got['total']['scheduled']), (1, len(self.jobs)))
        self.assertEqual((got['games'][1]['state'], got['games'][1]['failures']),
                         ('failed', [dict(error='RuntimeError', reason='engine fault')]))
        self.assertEqual(got['complete'], ['dev', 'calibration'])
        self.assertFalse((self.run.home/'reference/train/datasets').exists())
        fixed = tool.collect(self.run, 2, retry=True)
        self.assertEqual((fixed['status'], fixed['games'][1]['state'], len(fixed['games'][1]['failures'])),
                         ('complete', 'played', 1))

    def test_replay_proves_games_and_forks_and_rejects_a_changed_ending(self):
        tool.freeze(self.run)
        tool.collect(self.run, 2)
        self.assertEqual(self.quiet(tool.replay, self.run, 2)['total']['replayed'], 2)
        self.assertEqual(self.quiet(tool.replay, self.run, 1, branches=True)['total']['forks_replayed'], 1)
        spec = archive.read(self.run.home/'reference/train/schedule.json.gz')
        path = tool._folder(self.run.home/'reference/train', spec, self.jobs[0])/'summary.json.gz'
        old = archive.read(path)
        path.unlink()
        # A clock ending rewritten as a win is refused, with or without a cause to match.
        for change in (dict(status='win', winners=[1]), dict(status='win', winners=[1], ending='conquest')):
            fake = dict(old, **change)
            if 'ending' in change:
                fake.update(subject=dict(old['subject'], target='win'), opponent=dict(old['opponent'], target='loss'))
            archive.write(path, fake)
            for done in (self.run.home/'pilot/replayed').glob('*'):
                done.unlink()
            with self.assertRaisesRegex(ValueError, 'contradicts|ended differently'):
                self.quiet(tool.replay, self.run, 1)
            path.unlink()

    def test_other_code_or_order_is_refused(self):
        tool.freeze(self.run)
        path = self.run.home/'pilot/order.json.gz'
        order = archive.read(path)
        for change in (dict(code=dict(order['code'], loop='0'*64)), dict(jobs=order['jobs'][::-1])):
            path.unlink()
            archive.write(path, dict(order, **change))
            with self.assertRaisesRegex(ValueError, 'other code or games'):
                tool.collect(self.run, 1)
        self.assertFalse((self.run.home/'reference').exists())

    def test_a_pilot_never_fits_qualifies_or_opens_a_test(self):
        tool.freeze(self.run)
        for call in (self.run.fit_heads, self.run.cycle, self.run.qualify, lambda: self.run._reference('test'),
                     lambda: self.run._record(self.run.home/'policy', self.study.pool(), self.jobs[:1]),
                     lambda: self.run._fit(self.run.home/'x', dict(task='value'))):
            with self.assertRaisesRegex(ValueError, 'cannot fit, qualify or test'):
                call()
        with self.assertRaises((ValueError, OSError)):
            stages.sample(self.run, 1)
        self.assertEqual({p.name for p in self.run.home.iterdir()}, {'protocol.json.gz', 'pilot'})
        (self.run.home/'heads').mkdir()
        with self.assertRaisesRegex(ValueError, 'later stage touched'):
            tool.report(self.run.home)

    def test_only_a_pilot_plan_is_accepted(self):
        plain = study.Study(fixture_plan())
        with self.assertRaisesRegex(ValueError, 'not a reference pilot'):
            tool.preview(plain)
        with self.assertRaisesRegex(ValueError, 'unknown study contract'):
            study.Study(dict(fixture_plan(), purpose='training'))


if __name__ == '__main__':
    unittest.main()

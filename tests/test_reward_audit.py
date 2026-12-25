"""Potentials, reports and the replay by the original code. Public scenes and a clock-only engine, no match.

RecordedTests freezes and records two pilot games with each registered producer, whose own code comes from
the Git history of this repository, and replays them in the isolated worker. In both, still_engine only lets
the clock run, so this proves identities and paths. Real changes of assets are in test_reward_assets.
"""
import ast
from copy import deepcopy
import io
import json
from math import isclose
from pathlib import Path
from random import Random
import shutil
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from loop_cases import SIM, scenario, siege_profile, simulator_available
from training.loop import archive, data, pool, rewards
from training.loop.protocol import NATURAL, digest
from training.loop.sim_evidence import Refused
from training.reward import assets, potential, replay, report

PROJECT = Path(__file__).resolve().parents[1]
OLD = '52e5426e4158b34be2e2a225127cae9f64ab4703'
FAKE = digest('fixture')


class PotentialTests(unittest.TestCase):
    def series(self, seed, n=9):
        r = Random(seed)
        return [r.uniform(-.9, .9) for _ in range(n)], [15.]*(n-1)+[r.uniform(.5, 14.5)], [r.uniform(-1, 1) for _ in range(n)]

    def test_the_margin_is_bounded_and_changes_its_sign_with_the_seats(self):
        for own, enemy, scale in ((0, 0, 1), (900, 100, 1000), (1e6, 0, 1), (375, 940, 6000)):
            m = potential.margin(own, enemy, scale)
            self.assertTrue(-1 < m < 1)
            self.assertEqual(m, -potential.margin(enemy, own, scale))
        # The example of the design: four rams for one town center.
        self.assertAlmostEqual(potential.margin(3000-940, 3000-375, 6000)-0, -.0529, places=3)
        for bad in ((-1, 0, 1), (1, 0, 0), (float('nan'), 0, 1)):
            with self.assertRaises(ValueError):
                potential.margin(*bad)

    def test_shaping_cancels_and_equals_a_critic_shifted_by_the_potential(self):
        for seed in range(20):
            phi, seconds, critic = self.series(seed)
            for z in (1., 0., -1.):
                for gamma, lam in ((1., 1.), (.98, .95), (.9, .3), (1., 0.)):
                    self.assertLess(potential.telescoped(phi, seconds, z, gamma), 1e-12)
                    self.assertLess(potential.equivalence(phi, seconds, z, critic, gamma=gamma, lam=lam), 1e-12)
                # Without discount and without a critic every advantage is the result minus the potential now.
                _, shaped = potential.rewards(phi, seconds, z)
                got, _ = rewards.gae(shaped, [0.]*(len(phi)+1), [1.]*len(phi), lam=1.)
                self.assertTrue(all(isclose(a, z-p, abs_tol=1e-12) for a, p in zip(got, phi)))
                self.assertAlmostEqual(sum(shaped), z-phi[0], places=12)

    def test_the_real_duration_of_the_short_last_step_counts(self):
        phi, seconds = [.2, .4], [15., 5.]
        _, shaped = potential.rewards(phi, seconds, 1., .98)
        self.assertAlmostEqual(shaped[0], .98**.25*.4-.2, places=15)
        self.assertAlmostEqual(potential.discounts(seconds, .98)[1], .98**(1/12), places=15)
        self.assertEqual(shaped[1], 1-.4)
        for bad in ([15., 0.], [15., -1.], [15.]):
            with self.assertRaises(ValueError):
                potential.rewards(phi, bad, 1.)

    def test_a_game_without_a_result_gets_no_last_reward_and_no_advantage(self):
        phi, seconds, critic = self.series(3)
        plain, shaped = potential.rewards(phi, seconds, None)
        self.assertEqual((plain[-1], shaped[-1]), (None, None))
        self.assertTrue(all(v == 0 for v in plain[:-1]))
        self.assertLess(potential.telescoped(phi, seconds, None, .98), 1e-12)
        with self.assertRaisesRegex(ValueError, 'only a finished game'):
            potential.equivalence(phi, seconds, None, critic, gamma=1., lam=1.)
        self.assertEqual([potential.result(r) for r in ('win', 'draw', 'loss', 'unresolved')], [1, 0, -1, None])
        with self.assertRaises(ValueError):
            potential.result('error')

    def test_a_specification_fixes_everything_and_only_registered_candidates_exist(self):
        names = {potential.version(potential.spec(c, FAKE, gamma=g)) for c in potential.CANDIDATES for g in (1., .98)}
        self.assertEqual(len(names), 6)
        self.assertTrue(all(n.startswith('terminal-asset-potential-v1/') for n in names))
        self.assertEqual(potential.version(None), 'terminal-signed-v1')
        for bad in (dict(c=.3), dict(c=0), dict(c=1., gamma=0), dict(c=1., lam=2), dict(c=1., evidence='x')):
            with self.assertRaises(ValueError):
                potential.spec(**{'evidence': FAKE, **bad})

    def test_the_referee_variant_stays_closed_and_its_interface_refuses_a_guess(self):
        with self.assertRaisesRegex(ValueError, 'no independently calibrated model'):
            potential.referee_potential()
        decision = dict(match=FAKE, snapshot=FAKE, seat=1, tick=30, hz=2, seconds=7.5)
        row = dict(decision, controller=FAKE, state='before-order', model=FAKE, calibration=FAKE, missing=[],
                   probabilities=dict(win=.5, draw=.1, loss=.4))
        self.assertIs(potential.referee_row(row, decision), row)
        unknown = dict(row, missing=['ten minute trend'], probabilities=None)
        self.assertIs(potential.referee_row(unknown, decision), unknown)
        for change in (dict(tick=0), dict(seconds=60), dict(state='after-order'), dict(calibration=None),
                       dict(probabilities=None), dict(probabilities=dict(win=.5, draw=.5, loss=.5)),
                       dict(missing=['ten minute trend']), dict(extra=1)):
            with self.assertRaises(ValueError, msg=str(change)):
                potential.referee_row({**row, **change}, decision)


def scene(limit=20, decisive=False, enemy=None):
    """Two ordinary controllers with something to buy. The period of 15 seconds leaves a short last step."""
    out = scenario(limit, decisive)
    out['units'] += [dict(label='tc2', owner=2, kind='town_center', pos=[40, 20])] if not decisive else []
    out['slots'][1].update({} if enemy is None else dict(stock=enemy))
    if decisive:
        out['orders'] = [dict(owner=1, actor='army', verb='assault', point=[19.5, 8.5])]
    return out


def recorded(config, **options):
    from training.loop.runner import Runner
    options = dict(dict(mode='scenario', seed=81, family='synthetic-micro', salt='test', source='synthetic', interval=3,
                        engine=FAKE), **options)
    return lambda: Runner(config, {1: dict(kind='fixed'), 2: dict(kind='base')}, **options)


def played(config):
    """(the plain recording, the ledger made from its replay)."""
    start = recorded(config)
    run = start()
    while not run.session.done:
        run.step()
    snapshot = run.snapshot()
    again = start()
    identity = dict(study=FAKE, job=digest(config), producer=replay.PRODUCERS['v3']['code'])
    body = replay.document(again, snapshot['body']['tape'], snapshot['sha256'], identity=identity)
    return run, again, body


def publish(folder, bodies):
    """The files that verify() would write for these ledgers."""
    games = [dict(position=i, split=b['split'], family=b['family'], opponent='base', reverse=False, job=b['job'],
                  artifact=FAKE, state='played', ledger=archive.write(folder/f'{b["job"]}.json.gz', b))
             for i, b in enumerate(bodies, 1)]
    archive.write(folder/replay.MANIFEST, dict(
        schema=replay.RUN, use=replay.USE, ledger=assets.LEDGER, code=replay.code(),
        producer=dict(name='v3', **replay.PRODUCERS['v3']), simulator=replay.SIMULATOR, study=FAKE, name='fixture', order=FAKE,
        first=1, upto=len(games), planned=len(games), games=games, source_files={}))
    return folder


@SIM
class LedgerTests(unittest.TestCase):
    """Two scenes of seconds through the ordinary Runner: one stopped by the clock, one with a real winner."""
    @classmethod
    def setUpClass(cls):
        cls.clock = played(scene())
        cls.won = played(scene(120, decisive=True))

    def folder(self, *bodies):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return publish(Path(temp.name), bodies)

    def test_the_audit_changes_neither_the_game_nor_any_model_input(self):
        for plain, audited, body in (self.clock, self.won):
            self.assertEqual(plain.snapshot(), audited.snapshot())
            self.assertEqual(digest(plain.decisions), digest(audited.decisions))
            text = json.dumps(body)
            for name in ('"x"', '"state"', '"mask"', '"action"', '"expert"', '"outputs"', '"probability"'):
                self.assertNotIn(name, text)
            self.assertFalse(set(body) & set(data.BASE)-{'family', 'split', 'match', 'source'})

    def test_every_sample_is_the_state_before_the_orders_of_its_decision(self):
        _, run, body = self.clock
        want = [[r['tick'], r['seat'], r['id']] for r in run.decisions]
        self.assertEqual([[s['tick'], d[0], d[2]] for s in body['samples'] for d in s['decisions']], want)
        # At the first decision nothing is paid yet. The purchase of that very decision appears later.
        first, second = body['samples'][:2]
        self.assertEqual((first['tick'], first['assets'], first['flows']), (0, body['opening'], {'1': {}, '2': {}}))
        self.assertEqual(first['assets']['1']['queue'], [0, 0, 0, 0])
        self.assertTrue(second['transfers']['1']['paid_queue'])
        self.assertEqual(second['tick'], 30)

    def test_a_hidden_change_of_the_enemy_moves_the_potential_and_no_input(self):
        poor, rich = (recorded(scene(enemy=[n, 0, 0, 0]))() for n in (100, 900))
        a, b = (r.preview(1) for r in (poor, rich))
        self.assertEqual((a['x'], a['state'], a['mask']), (b['x'], b['state'], b['mask']))
        one, two = (assets.Book(r.session._world).assets() for r in (poor, rich))
        self.assertEqual(one[1], two[1])
        self.assertNotEqual(one[2], two[2])

    def test_the_clock_gives_no_result_and_a_real_win_gives_both(self):
        body = report.check(self.clock[2])
        self.assertEqual((body['ending']['reason'], body['ending']['natural']), ('timeout', False))
        t = report.trajectory(body, 1)
        self.assertEqual((t['seconds'], t['z']), ([15., 5.], None))
        body = report.check(self.won[2])
        self.assertIn(body['ending']['reason'], NATURAL)
        self.assertEqual([report.trajectory(body, k)['z'] for k in (1, 2)], [1, -1])

    def test_points_draws_errors_and_unknown_causes_never_become_a_result(self):
        class Run:
            def __init__(self, status, winners, reason):
                self.ending = reason
                self.session = type('S', (), dict(seats=(1, 2), done=True, turn=type('T', (), dict(status=status, winners=winners))))
        for case in (('win', (1,), 'score'), ('draw', (), 'time'), ('timeout', (), 'timeout'), ('win', (1,), 'invented')):
            end = replay.endings(Run(*case))
            self.assertEqual((end['natural'], set(end['results'].values())), (False, {'unresolved'}), case)
        with self.assertRaises(ValueError):
            replay.endings(Run('win', (1,), None))
        run = recorded(scene())()
        run.step()
        _, samples, end = replay.walk(recorded(scene())(), run.tape)
        self.assertEqual((end['reason'], set(end['results'].values()), len(samples)), ('recording_truncated', {'unresolved'}, 2))

    def test_the_report_shows_all_candidates_and_chooses_none(self):
        folder = self.folder(self.clock[2], self.won[2])
        found = report.describe([folder], gamma=.98, lam=.95)
        self.assertEqual((found['selected'], found['use']['reward_fit'], found['use']['training']), (None, False, False))
        self.assertEqual(found['coverage']['endings'], {'timeout': 1, self.won[2]['ending']['reason']: 1})
        self.assertEqual((found['coverage']['audited'], found['coverage']['natural']), (2, 1))
        self.assertEqual(set(found['specifications']), {'0.25', '0.5', '1.0'})
        clock, won = found['games']
        for side in clock['seats']:
            self.assertEqual((side['A'], side['last_step']), (dict(z=None, last_reward=None), 5.))
            self.assertTrue(all(b['last_reward'] is None and 'advantage' not in b for b in side['B'].values()))
        for side, z in zip(won['seats'], (1, -1)):
            self.assertEqual(side['A']['z'], z)
            for c, b in side['B'].items():
                self.assertLess(b['equivalence_error'], 1e-9)
                self.assertAlmostEqual(b['phi']['first'], float(c)*side['margin']['first'], places=12)
        self.assertEqual(report.describe([folder], gamma=.98, lam=.95), found)
        with self.assertRaisesRegex(ValueError, 'twice'):
            report.describe([folder, folder])

    def test_damaged_or_invented_evidence_is_refused(self):
        good = self.won[2]

        def bend(change):
            body = deepcopy(good)
            change(body)
            return body
        cases = {
            'does not balance': lambda b: b['samples'][-1]['assets']['1']['stock'].__setitem__(0, 9999),
            'missing asset category': lambda b: b['samples'][0]['assets']['1'].pop('queue'),
            'out of order': lambda b: b['samples'][-1].update(tick=0),
            'incomplete ledger': lambda b: b.update(samples=b['samples'][:1]),
            'a sample without a decision': lambda b: b['samples'][0].update(decisions=[]),
            'against its cause': lambda b: b['ending']['results'].update({'1': 'loss'}),
            'invented natural ending': lambda b: b['ending'].update(reason='score'),
            'not a ledger of this version': lambda b: b['use'].update(training=True),
            'invalid ledger amounts': lambda b: b['samples'][1]['flows']['1'].update(bonus=[1, 0, 0, 0]),
            'missing decision': lambda b: b['samples'][0]['decisions'][0].__setitem__(1, 7)}
        for reason, change in cases.items():
            with self.subTest(reason), self.assertRaisesRegex(ValueError, reason):
                report.check(bend(change))
        with self.assertRaisesRegex(ValueError, 'not a ledger'):
            report.check(dict(good, x=[0.]))
        folder = self.folder(good)
        (folder/'extra.json.gz').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'missing or additional'):
            report.load(folder)
        folder = self.folder(good, self.clock[2])
        name = folder/f'{good["job"]}.json.gz'
        name.unlink()
        archive.write(name, bend(lambda b: b.update(inputs=digest('other'))))
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            report.load(folder)

    def test_a_changed_tape_or_a_forced_branch_is_refused(self):
        plain = self.clock[0]
        tape = deepcopy(plain.tape)
        tape[1]['frame'] = FAKE
        with self.assertRaisesRegex(Refused, 'replay_diverged'):
            replay.walk(recorded(scene())(), tape)
        with self.assertRaisesRegex(Refused, 'not_a_natural_parent_game'):
            replay.walk(recorded(scene())(), [dict(plain.tape[0], forced={'1': 0})])


# --- the original code of each producer ---

RECORD = '''
import json, sys
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
producer, base, plan, profile = sys.argv[4:]
sys.path[:0] = [sys.argv[1], producer, sys.argv[2]]
from training.loop import engines
from training.loop.experiment import Experiment
from still_engine import still
engines.checkout = lambda *a: None
spec = spec_from_file_location('loop_reference_pilot', producer+'/tools/loop_reference_pilot.py')
pilot = module_from_spec(spec)
spec.loader.exec_module(pilot)
sys.stdout = sys.stderr
with still(end=int(sys.argv[3])):
    run = Experiment(pilot.reference.build(Path(plan), Path(profile)), Path(base))
    pilot.freeze(run)
    pilot.collect(run, 2)
print(run.home, file=sys.__stdout__)
'''
END = 70    # seconds, so the last step of 15 is a short one
STILL = ('from training.loop import engines; engines.checkout = lambda *a: None; sys.path.append(%r); '
         'from still_engine import _step; from sim.session import Session; Session.step = _step(%d, "win", (1,)); ')


@SIM
class RecordedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from training.loop import engines
        if engines.kernel() != replay.SIMULATOR['kernel']:
            raise unittest.SkipTest('the registered producers name AOE2_sim a4d23fc2')
        cls.engine = engines.package().parent
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        old = cls.root/'producer'
        old.mkdir()
        packed = subprocess.run(['git', 'archive', OLD, 'training', 'tools', 'candidates', 'experiments/learning'],
                                cwd=PROJECT, capture_output=True, check=False)
        if packed.returncode:
            raise unittest.SkipTest('the history of this checkout does not reach the producer of PR83')
        subprocess.run(['tar', '-x', '-C', str(old)], input=packed.stdout, check=True)
        cls.producers = dict(v2=old, v3=PROJECT)
        profile = cls.root/'profile'
        profile.mkdir()
        siege_profile(profile)
        plan = PROJECT/'experiments/learning/reference-pilot-v2.json'
        running = {name: subprocess.Popen(
            [sys.executable, '-S', '-B', '-c', RECORD, str(cls.engine), str(PROJECT/'tests'), str(END), str(folder),
             str(cls.root/name), str(plan), str(profile)], cwd=cls.root, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE) for name, folder in cls.producers.items()}
        ended = {name: (*p.communicate(), p.returncode) for name, p in running.items()}
        for name, (_, trace, failed) in ended.items():
            if failed:
                raise AssertionError(f'{name}: {trace[-3000:]}')
        cls.homes = {name: Path(home.strip()) for name, (home, *_) in ended.items()}

    def setUp(self):
        # A test simulator can be an export. The command itself always checks the clone.
        from training.loop import engines
        for p in (patch.object(engines, '_checkout', type('C', (), dict(cache_clear=staticmethod(lambda: None)))),
                  patch.object(engines, 'checkout', lambda *a: None),
                  patch.object(replay, 'BOOT', replay.BOOT.replace(
                      'spec = find', STILL % (str(PROJECT/'tests'), END)+'spec = find'))):
            p.start()
            self.addCleanup(p.stop)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)

    def verify(self, name, **options):
        options = dict(dict(producer=self.producers[name], upto=3), **options)
        with redirect_stderr(io.StringIO()):
            return replay.verify(self.homes[name], self.engine, self.out/name, **options)

    def test_each_source_is_replayed_by_its_own_code_and_only_read(self):
        self.assertNotEqual(*(archive.read(h/'protocol.json.gz')['engine'] for h in self.homes.values()))
        for name, home in self.homes.items():
            before = {p: p.read_bytes() for p in home.rglob('*') if p.is_file()}
            manifest = self.verify(name)
            self.assertEqual({p: p.read_bytes() for p in home.rglob('*') if p.is_file()}, before)
            self.assertEqual((manifest['producer']['name'], [g['state'] for g in manifest['games']]),
                             (name, ['played', 'played', 'pending']))
            self.assertIsNone(manifest['games'][2]['ledger'])
            found = report.describe([self.out/name])
            self.assertEqual((found['coverage']['planned'], found['coverage']['states']), (64, dict(played=2, pending=1)))
            for game in found['games']:
                self.assertEqual([s['A']['z'] for s in game['seats']], [1, -1])
                self.assertEqual([s['last_step'] for s in game['seats']], [10., 10.])
                self.assertEqual(game['exchange']['shared_decisions'], 5)
                self.assertGreater(game['seats'][0]['opening_assets'], 0)

    def test_no_code_stands_in_for_another(self):
        with self.assertRaisesRegex(Refused, 'producer_folder_is_not/PR83'):
            self.verify('v2', producer=PROJECT)
        with self.assertRaisesRegex(Refused, 'producer_folder_is_not/PR88'):
            self.verify('v3', producer=self.producers['v2'])
        # Even past the parent, the worker compares what it really imported.
        rows = [r for r in replay.planned(self.homes['v2'], archive.read(self.homes['v2']/'protocol.json.gz')) if r['artifact']]
        job = dict(home=str(self.homes['v2']), producer=str(PROJECT), sources=replay.PRODUCERS['v2']['code'],
                   games=rows[:1], folder=str(self.out))
        with self.assertRaisesRegex(Refused, 'producer_not_registered'):
            replay.isolated(self.engine, PROJECT, job, timeout=600)
        frozen = archive.read(self.homes['v3']/'protocol.json.gz')
        with self.assertRaisesRegex(Refused, 'producer_not_registered'):
            replay.registered(dict(frozen, engine=FAKE))
        with self.assertRaisesRegex(Refused, 'another_simulator'):
            replay.registered(dict(frozen, plan={k: v for k, v in frozen['plan'].items() if k != 'engine'}))
        self.assertEqual(list(self.out.iterdir()), [])

    def test_a_damaged_recording_refuses_the_whole_call(self):
        home = self.out/'copy'/self.homes['v3'].name
        shutil.copytree(self.homes['v3'], home)
        second = replay.planned(home, archive.read(home/'protocol.json.gz'))[1]
        path = home/'reference'/second['split']/'games'/second['artifact']/'evidence.json.gz'
        raw = path.read_bytes()
        path.chmod(0o644)
        path.unlink()
        path.write_bytes(raw[:-20])
        with patch.dict(self.homes, v3=home), self.assertRaisesRegex(Refused, 'game_2/'):
            self.verify('v3', upto=2)
        self.assertEqual([p.name for p in self.out.iterdir()], ['copy'])
        with patch.dict(self.homes, v3=home):
            self.assertEqual(len(self.verify('v3', upto=1)['games']), 1)

    def test_a_formal_study_and_positions_without_a_game_are_refused(self):
        from training.open_data import sheet
        frozen = archive.read(self.homes['v3']/'protocol.json.gz')
        formal = sheet.formal(sheet.load(), 'open-matrix-v1-3000-early', sheet.PARENTS)
        with self.assertRaisesRegex(Refused, 'formal_study'):
            replay.planned(self.homes['v3'], dict(frozen, plan=formal))
        with self.assertRaisesRegex(Refused, 'no_recorded_game'):
            self.verify('v3', first=5, upto=8)
        with self.assertRaisesRegex(Refused, 'positions_go'):
            self.verify('v3', upto=65)
        with self.assertRaisesRegex(Refused, 'new_folder_elsewhere'):
            replay.verify(self.homes['v3'], self.engine, self.homes['v3']/'audit')


class SourceTests(unittest.TestCase):
    """Which study may be read at all. Only protocols, no recording and no engine: both raise if touched."""
    def setUp(self):
        from training.open_data import sheet
        self.sheet, self.table = sheet, sheet.load()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    @staticmethod
    def plan(name):
        return json.loads((PROJECT/f'experiments/learning/{name}.json').read_bytes())

    @staticmethod
    def frozen(plan, **more):
        from training.loop.study import assignments
        return dict(dict(plan=plan, openings=assignments(plan), engine=digest(replay.PRODUCERS['v3']['code']), pool=FAKE),
                    **more)

    def verify(self, frozen):
        """The ordinary entry on a study whose first game looks recorded. Returns the files it read."""
        from training.loop import engines, games
        home = self.root/digest(frozen)
        archive.write(home/'protocol.json.gz', frozen)
        plan, root, settings = frozen['plan'], home/'reference/train', dict(fixture=True)
        jobs = list(games.schedule(plan['cases'], self.frozen(plan)['openings']['train'], [plan['teach']], plan['known'],
                                   salt=plan['salt'], split='train', stage='reference'))
        archive.write(root/'schedule.json.gz', dict(pool=frozen['pool'], engine=frozen['engine'], jobs=jobs, settings=settings))
        key = digest(dict(pool=frozen['pool'], job=jobs[0], options=settings))
        archive.write(root/'games'/key/'summary.json.gz', {})
        self.read, plain = [], archive.read

        def read(path, *args):
            self.read.append(Path(path).name)
            return plain(path, *args)

        def touched(*_):
            raise AssertionError('the engine was checked out')
        with patch.object(archive, 'read', read), patch.object(engines, 'checkout', touched):
            replay.verify(home, self.root/'engine', self.root/'out')

    def refuse(self, reason, frozen):
        with self.assertRaisesRegex(Refused, reason) as caught:
            self.verify(frozen)
        self.assertEqual((caught.exception.status, self.read), ('BLOCKED', ['protocol.json.gz']))
        self.assertFalse((self.root/'out').exists())
        with self.assertRaisesRegex(Refused, reason):
            replay.planned(self.root, frozen)

    def test_every_approved_diagnosis_is_a_committed_pilot_and_reaches_the_engine(self):
        plans = {'reference-pilot-v2': self.plan('reference-pilot-v2'),
                 **{c['name']: self.sheet.cell(self.table, c['name']) for c in self.table['matrix']['cells']}}
        self.assertEqual({k: digest(p) for k, p in plans.items()}, replay.SOURCES)
        for name, plan in plans.items():
            self.assertEqual((plan['purpose'], plan['name']), ('reference-pilot', name))
            frozen = self.frozen(plan)
            self.assertEqual(replay.approved(frozen), name)
            with self.assertRaisesRegex(AssertionError, 'checked out'):
                self.verify(frozen)

    def test_an_old_formal_plan_without_a_purpose_is_refused(self):
        plan = self.plan('siege-hold-v2')
        self.assertNotIn('purpose', plan)
        self.assertIsNone(self.sheet.owner(plan))       # the registration alone would let it pass
        self.refuse('only_a_public_reference_pilot', self.frozen(plan))

    def test_every_other_committed_plan_and_every_formal_variant_is_refused(self):
        for path in sorted((PROJECT/'experiments/learning').glob('*.json')):
            plan = json.loads(path.read_bytes())
            if plan.get('schema') == 'ab.loop.study.v1' and plan['name'] not in replay.SOURCES:
                with self.subTest(path.name), self.assertRaises(Refused):
                    replay.approved(self.frozen(plan))
        for name, mode, plan in self.sheet.variants(self.table):
            with self.subTest(name, mode=mode):
                self.refuse('formal_study', self.frozen(plan))

    def test_a_purpose_or_an_identity_that_was_written_in_does_not_help(self):
        old, pilot = self.plan('siege-hold-v2'), self.plan('reference-pilot-v2')
        formal = self.sheet.formal(self.table, 'open-matrix-v1-3000-early', self.sheet.PARENTS)
        label = {k: pilot[k] for k in ('purpose', 'name', 'salt', 'first_seed')}
        for plan in (dict(old, purpose='reference-pilot'), dict(old, **label), dict(formal, purpose='reference-pilot'),
                     dict(formal, **label), dict(pilot, families=old['families']), dict(pilot, name='reference-pilot-v3'),
                     dict(pilot, first_seed=formal['first_seed'])):
            self.refuse('diagnosis_not_approved', self.frozen(plan))
        for purpose in (None, '', 'formal', 'reference-pilot ', ['reference-pilot'], True):
            self.refuse('only_a_public_reference_pilot', self.frozen(dict(pilot, purpose=purpose)))
        self.refuse('only_a_public_reference_pilot', self.frozen({k: v for k, v in pilot.items() if k != 'purpose'}))
        # The approved plan with the openings of another study, or with its own sealed ones as open games.
        own = self.frozen(pilot)['openings']
        for openings in (self.frozen(formal)['openings'], dict(own, train=own['test'])):
            self.refuse('other_openings', self.frozen(pilot, openings=openings))


class SeparationTests(unittest.TestCase):
    def test_no_player_trainer_or_dataset_can_reach_the_audit(self):
        own = {PROJECT/'tools/loop_reward_audit.py', *(PROJECT/'training/reward').glob('*.py')}
        found = [str(p.relative_to(PROJECT)) for folder in ('training', 'tools', 'candidates', 'experiments')
                 for p in (PROJECT/folder).rglob('*.py') if p not in own
                 and any(s in p.read_text(encoding='utf8', errors='replace') for s in ('training.reward ', 'training.reward.',
                                                                                     'training.reward\n', 'loop_reward_audit'))]
        self.assertEqual(found, [])

    def test_the_audit_uses_no_learner_and_changes_no_registered_code(self):
        for path in (PROJECT/'training/reward').glob('*.py'):
            names = {f'{getattr(n, "module", "") or ""}.{a.name}' for n in ast.walk(ast.parse(path.read_text(encoding='utf8')))
                     if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
            self.assertFalse([n for n in names if any(w in n for w in ('torch', 'numpy', 'learner', 'experiment'))], path.name)
        from training.referee_data import schema
        for name, profile in (('v2', schema.V2), ('v3', schema.V3)):
            self.assertEqual(replay.PRODUCERS[name]['code'], profile.sources)
        self.assertEqual(replay.SIMULATOR, schema.PIN_V2)
        self.assertEqual(pool._tree(PROJECT/'training/loop'), replay.PRODUCERS['v3']['code']['loop'])

    def test_the_command_has_no_fit_and_reports_a_refusal(self):
        from importlib.util import module_from_spec, spec_from_file_location
        spec = spec_from_file_location('loop_reward_audit', PROJECT/'tools/loop_reward_audit.py')
        tool = module_from_spec(spec)
        spec.loader.exec_module(tool)
        for command in ('fit', 'check', 'select'):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                tool.main([command])
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(tool.main(['report', '/nonexistent']), 2)
        self.assertEqual(json.loads(out.getvalue())['status'], 'INVALID')


if __name__ == '__main__':
    unittest.main()

"""One game keeps one name however its settings are ordered, and a replay starts from the recorded text.

No match is simulated here, see still_engine. Real games belong to the pilot commands.
"""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from loop_cases import SIM, siege_profile
from still_engine import still
from training.loop import archive, engines, games, identity, proof
from training.loop.experiment import Experiment
from training.loop.protocol import digest, encode
from training.loop.runner import Runner

PROJECT = Path(__file__).resolve().parents[1]
PLANS = PROJECT/'experiments/learning'


def load(name):
    spec = spec_from_file_location(name, PROJECT/'tools'/f'{name}.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pilot, source = load('loop_reference_pilot'), load('loop_source_replay')


def ordered(value):
    """The same values in the key order an archive gives them back."""
    return json.loads(encode(value))


def quiet(call, *args, **kwargs):
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return call(*args, **kwargs)


class NameTests(unittest.TestCase):
    def test_only_the_new_version_names_values_and_an_old_name_never_changes(self):
        head = dict(version=identity.VERSION, specification='{"b": 1, "a": [2, 3]}', seed=1)
        same = dict(head, specification='{"a": [2, 3], "b": 1}')
        self.assertEqual(identity.match(head), identity.match(same))
        for text in ('{"b": 1, "a": [3, 2]}', '{"b": 2, "a": [2, 3]}', '{"b": 1}'):
            self.assertNotEqual(identity.match(dict(head, specification=text)), identity.match(head))
        old, moved = (dict(h, version='ab.loop.runner.v3') for h in (head, same))
        self.assertEqual(identity.match(old), digest(old))
        self.assertNotEqual(identity.match(old), identity.match(moved))
        self.assertNotIn(identity.match(head), (digest(head), identity.match(old)))

    def test_the_header_is_everything_that_was_not_played(self):
        body = {k: k for k in (*identity.PLAYED, 'version', 'players')}
        self.assertEqual(identity.header(body), dict(version='version', players='players'))
        self.assertEqual(proof.PLAYED, identity.PLAYED)


def pinned(case):
    if engines.kernel() in engines.UNDECLARED:
        case.skipTest('the pilot plan names AOE2_sim a4d23fc2')
    # A test simulator can be an export. The commands themselves always check the clone.
    p = patch.object(engines, 'checkout')
    p.start()
    (case.addClassCleanup if isinstance(case, type) else case.addCleanup)(p.stop)


@SIM
class OpeningTests(unittest.TestCase):
    """Tick 0 of the first pilot game. The session never steps."""
    def setUp(self):
        pinned(self)
        p = patch.object(Runner, 'step', side_effect=AssertionError('must not play'))
        p.start()
        self.addCleanup(p.stop)
        with tempfile.TemporaryDirectory() as path:
            self.study = pilot.reference.build(PLANS/'reference-pilot-v2.json', siege_profile(Path(path)))
        self.job, self.pool = self.study.reference_jobs('train')[0], self.study.pool()
        self.options = dict(rules=self.study.rules, book=self.study.book)

    def open(self, job=None, **options):
        return games.setup(self.pool, job or self.job, **{**self.options, **options})[0]

    def test_a_sorted_archive_names_the_same_game_and_restores_the_recorded_order(self):
        first = self.open()
        again = self.open(**{k: ordered(v) for k, v in self.options.items()})
        self.assertNotEqual(first.spec, again.spec)     # the profile really is unsorted
        self.assertEqual(first.match, again.match)
        self.assertNotEqual(first.session.checksum, again.session.checksum)
        snapshot = first.snapshot()
        run, _ = proof.reopen(self.pool, self.job, {k: ordered(v) for k, v in self.options.items()},
                              ordered(snapshot), first.match)
        self.assertEqual((run.spec, run.session.checksum, run.snapshot()), (first.spec, first.session.checksum, snapshot))

    def test_a_real_difference_gives_another_name_and_is_reported(self):
        first = self.open()
        rules, book = deepcopy(self.options['rules']), deepcopy(self.options['book'])
        unit = next(v for v in rules['types'].values() if v.get('hp'))
        unit['hp'] += 1
        book['tactics']['shelter'] += 1
        cases = {'specification.rules': dict(rules=rules), 'specification.book': dict(book=book),
                 'specification.reverse': dict(job=dict(self.job, reverse=not self.job['reverse'])),
                 'period': dict(period=30)}
        for field, change in cases.items():
            with self.subTest(field):
                job = change.pop('job', self.job)
                self.assertNotEqual(self.open(job, **change).match, first.match)
                with self.assertRaisesRegex(ValueError, f'other settings than the frozen game: .*{field}'):
                    proof.reopen(self.pool, job, {**self.options, **change}, first.snapshot(), first.match)
        for job in self.study.reference_jobs('train')[2:5:2]:   # another opponent, another opening
            self.assertNotEqual(self.open(job).match, first.match)
            with self.assertRaisesRegex(ValueError, 'other settings than the frozen game: .*(players|seed)'):
                proof.reopen(self.pool, job, self.options, first.snapshot(), first.match)
        with self.assertRaisesRegex(ValueError, 'match identity mismatch'):
            proof.reopen(self.pool, self.job, self.options, first.snapshot(), digest('another match'))


@SIM
class PilotTests(unittest.TestCase):
    """freeze, collect and the official replay of two mirrored games with an unsorted profile."""
    @classmethod
    def setUpClass(cls):
        pinned(cls)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.base, plan = Path(temp.name), PLANS/'reference-pilot-v2.json'
        profile = siege_profile(cls.base)
        with still(end=75):
            cls.run_ = Experiment(pilot.reference.build(plan, profile), cls.base/'data')
            pilot.freeze(cls.run_)
            quiet(pilot.collect, cls.run_, 2)
        for name in ('match.rules.json', 'combined.json'):     # only the order of the files changes
            (profile/name).write_bytes(encode(json.loads((profile/name).read_bytes())))
        cls.sorted = Experiment(pilot.reference.build(plan, profile), cls.base/'data')
        cls.root = cls.run_.home/'reference/train'

    def summary(self, i):
        return pilot._state(self.run_.home, self.run_.study.frozen, pilot._jobs(self.run_.study.frozen)[i])[0]

    def prove(self, summary, root=None, **options):
        with still(end=75):
            return proof.prove(root or self.root, self.run_.study.pool(), summary, **options)

    def test_the_official_replay_proves_parent_and_forks(self):
        self.assertEqual(self.sorted.study.id, self.run_.study.id)
        with still(end=75):
            got = quiet(pilot.replay, self.sorted, 2, branches=True)
        self.assertEqual((got['total']['forks_replayed'], got['total']['natural']), (2, 2))
        s = self.summary(0)
        with still(end=75):
            whole = archive.restore_at(self.root, self.sorted.study.pool(), s)
            p = next(p for p in s['probes'] if p['status'] == 'branched')
            part = archive.restore_at(self.root, self.sorted.study.pool(), s, branch=p['start'])
        self.assertEqual((whole.session.checksum, part.snapshot()['sha256']), (s['hash'], p['start']))

    def test_another_end_other_options_or_foreign_seat_rows_are_no_proof(self):
        s, other = self.summary(0), self.summary(1)
        with still(end=75, status='draw', winners=()), self.assertRaisesRegex(ValueError, 'divergent'):
            proof.prove(self.root, self.run_.study.pool(), s)
        with self.assertRaisesRegex(ValueError, 'recorded under other options'):
            self.prove(s, options=dict(period=15))
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)/'train'
            shutil.copytree(self.root, root)
            seat = root/'games'/s['artifact']/'recording.json.gz'
            seat.unlink()
            shutil.copy(self.root/'games'/other['artifact']/'recording.json.gz', seat)
            with self.assertRaisesRegex(ValueError, 'seat rows of another game'):   # even with a matching digest
                self.prove(dict(s, recording=other['recording']), root)


COLLECT = '''
import json, sys
from pathlib import Path
from unittest.mock import patch
sys.path[:0] = sys.argv[1:4]
from still_engine import still
from importlib.util import module_from_spec, spec_from_file_location
from training.loop import engines
from training.loop.experiment import Experiment
spec = spec_from_file_location('loop_reference_pilot', sys.argv[2]+'/tools/loop_reference_pilot.py')
tool = module_from_spec(spec); spec.loader.exec_module(tool)
with patch.object(engines, 'checkout'), still(end=75):
    study = tool.reference.build(Path(sys.argv[2])/'experiments/learning/reference-pilot-v1.json', Path(sys.argv[4]))
    run = Experiment(study, Path(sys.argv[5]))
    tool.freeze(run); tool.collect(run, 1)
    try: tool.replay(run, 1)
    except ValueError as e: print(json.dumps([str(run.home), str(e)]))
'''
WORKER = ('import sys; sys.path.append({tests!r}); import still_engine; held = still_engine.still(end=75); '
          'held.__enter__(); from training.loop import engines; engines.checkout = lambda *a: None; module._worker()')


@SIM
class OldProducerTests(unittest.TestCase):
    """The original PR77 code records, cannot replay its own archive, and is then proved by itself."""
    def test_the_recorded_study_is_proved_by_its_own_code_and_stays_untouched(self):
        pinned(self)
        revision, known = next(iter(source.PRODUCERS.items()))
        with tempfile.TemporaryDirectory() as path:
            base = Path(path)
            producer, profile, helper = (base/n for n in ('producer', 'profile', 'helper'))
            for folder in (producer, profile, helper):
                folder.mkdir()
            shutil.copy(PROJECT/'tests/still_engine.py', helper)
            tree = subprocess.run(['git', 'archive', revision, 'training', 'tools', 'experiments/learning'],
                                  cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
            if tree.returncode:
                self.skipTest('the producer commit is not in this clone')
            subprocess.run(['tar', '-x', '-C', str(producer)], input=tree.stdout, check=True)
            engine = engines.package().parent
            done = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', COLLECT, str(engine), str(producer), str(helper),
                                   str(siege_profile(profile)), str(base/'data')], stdout=subprocess.PIPE, check=True)
            home, refusal = json.loads(done.stdout.splitlines()[-1])
            self.assertEqual(refusal, 'evidence mismatch')      # the reported defect
            before = source.files(home)
            boot = source.BOOT.replace('module._worker()', WORKER.format(tests=str(helper)))
            with patch.object(source, 'BOOT', boot):
                with self.assertRaisesRegex(ValueError, 'new folder outside'):
                    source.verify(home, producer, engine, Path(home)/'proof')
                report = quiet(source.verify, home, producer, engine, base/'proof', upto=2)
                tool = producer/'tools/loop_support.py'
                tool.write_text(tool.read_text(encoding='utf8')+'\n', encoding='utf8')
                with self.assertRaisesRegex(ValueError, 'does not hold the files'):
                    source.verify(home, producer, engine, base/'other')
            self.assertEqual(source.files(home), before)
            self.assertEqual(([g['state'] for g in report['games']], report['proved']), (['played', 'pending'], 1))
            self.assertEqual(report['games'][0]['proof']['forks'], 4)
            self.assertEqual((report['producer']['revision'], report['code']['loop']), (revision, known['loop']))
            self.assertEqual(set(report['verifier']), {'loop_source_replay.py', 'proof.py'})
            self.assertEqual(report['source_files'], before)
            self.assertFalse(report['training_eligible'] or (base/'other').exists())
            order = archive.read(Path(home)/'pilot/order.json.gz')
            with self.assertRaisesRegex(ValueError, 'not registered'):
                source.producer_of(producer, dict(order['code'], loop='0'*64))


if __name__ == '__main__':
    unittest.main()

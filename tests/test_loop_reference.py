"""Partition runs on a throwaway frozen study with three-second synthetic matches."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec, module_from_spec, spec_from_file_location
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from loop_cases import SIM
from test_loop_study import FixturesOnly, fixture_plan
from training.loop import archive, engines
from training.loop.__main__ import main as command
from training.loop.pool import builtin, entry
from training.loop.study import Study

PROJECT = Path(__file__).resolve().parents[1]
# AOE2_sim has its own tools package, which comes first on the documented test path.
_spec = spec_from_file_location('loop_reference', PROJECT/'tools'/'loop_reference.py')
tool = module_from_spec(_spec)
_spec.loader.exec_module(tool)

# Same as python -m, but every match is marked synthetic and workers are spawned as on Windows.
LAUNCH = """
import multiprocessing, runpy, sys
from training.loop.experiment import Experiment
record = Experiment._record
Experiment._record = lambda self, *a, **k: record(self, *a, source='synthetic', **k)
multiprocessing.set_start_method('spawn')
sys.argv[0] = 'loop_reference'
runpy.run_module('tools.loop_reference', run_name='__main__', alter_sys=True)
"""


def tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob('*') if p.is_file()}


@SIM
class ReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        origin = find_spec('sim').origin
        if origin is None:
            raise unittest.SkipTest('only an empty sim submodule here, add AOE2_sim to PYTHONPATH')
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.top = Path(cls.temp.name).resolve()
        sim = Path(origin).resolve().parent
        cls.earlier = engines.kernel() in engines.UNDECLARED
        cls.engine = sim.parent
        cls.profile = cls.top/'profile'
        cls.profile.mkdir()
        shutil.copyfile(sim/'reference.json', cls.profile/'match.rules.json')
        shutil.copyfile(sim/'combined.json', cls.profile/'combined.json')
        cls.rules = json.loads((cls.profile/'match.rules.json').read_bytes())
        cls.book = json.loads((cls.profile/'combined.json').read_bytes())
        cls.plan = cls.top/'plan.json'
        cls.plan.write_text(json.dumps(fixture_plan(cls.book)), encoding='utf8')
        cls.study = Study(fixture_plan(cls.book), rules=cls.rules, book=cls.book)
        # The uninterrupted main command is the yardstick for every partition.
        main = FixturesOnly(cls.study, cls.top/'main'/'rl-loop')
        cls.expected = main.reference()
        cls.golden = tree(main.base)
        # Frozen by the real command line, which the tool has to reproduce.
        with patch.object(sys, 'path', list(sys.path)), redirect_stdout(io.StringIO()):
            command(['freeze', '--plan', str(cls.plan), '--engine', str(cls.engine),
                     '--profile', str(cls.profile), '--data-root', str(cls.top/'frozen')])
        cls.frozen = cls.top/'frozen'/'training'/'rl-loop'

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()/'rl-loop'
        shutil.copytree(self.frozen, self.base)
        self.home = self.base/('synthetic-'+self.study.id[:16])

    def arguments(self, split='train', home=None, **changed):
        values = dict(plan=self.plan, engine=self.engine, profile=self.profile, workers=1)
        values.update(changed)
        return [str(home or self.home), '--split', split,
                *(str(part) for k, v in values.items() for part in ('--'+k, v))]

    def call(self, *args, **kwargs):
        out = io.StringIO()
        with patch.object(tool, 'Experiment', FixturesOnly), patch.object(sys, 'path', list(sys.path)), \
                redirect_stdout(out):
            tool.main(self.arguments(*args, **kwargs))
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def refuse(self, reason, *args, **kwargs):
        before = tree(self.base)
        with patch.object(FixturesOnly, '_reference', side_effect=AssertionError('must not play')), \
                self.assertRaisesRegex(SystemExit, reason):
            self.call(*args, **kwargs)
        self.assertEqual(tree(self.base), before)

    def test_partitions_equal_the_main_command_and_resume_from_cache(self):
        for split in ('calibration', 'train', 'dev'):
            before = tree(self.base)
            lines = self.call(split)
            jobs = self.study.reference_jobs(split)
            self.assertEqual([x['done'] for x in lines[:-1]], list(range(1, len(jobs)+1)))
            self.assertTrue(all(x['scheduled'] == len(jobs) and x['cached'] is False for x in lines[:-1]))
            self.assertEqual(lines[-1], json.loads(json.dumps(
                dict(study=self.study.id, split=split, result=self.expected[split]))))
            after = tree(self.base)
            self.assertEqual({k: after[k] for k in before}, before)
            self.assertTrue(all(k.startswith(f'{self.home.name}/reference/{split}/')
                                for k in after.keys()-before.keys()))
        self.assertEqual(tree(self.base), self.golden)
        self.assertTrue(all(x['cached'] for x in self.call('dev')[:-1]))
        # The main command accepts the result and adds nothing.
        seen = []
        run = FixturesOnly(self.study, self.base, progress=seen.append)
        self.assertEqual(run.reference(), self.expected)
        self.assertTrue(seen and all(x['cached'] for x in seen))
        self.assertEqual(tree(self.base), self.golden)

    def test_three_spawning_processes_beside_the_simulators_own_tools_package(self):
        engine = self.engine
        if self.earlier:
            engine = self.base.parent/'AOE2_sim'
            shutil.copytree(self.engine/'sim', engine/'sim', ignore=shutil.ignore_patterns('__pycache__'))
            (engine/'tools').mkdir()
            (engine/'tools'/'__init__.py').write_text('', encoding='utf8')
        # A named engine has to stay its exact clone, which brings the real package.
        self.assertTrue((engine/'tools'/'__init__.py').is_file())
        env = dict(os.environ, PYTHONPATH='', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1')
        running = [subprocess.Popen(
            [sys.executable, '-X', 'utf8', '-c', LAUNCH, *self.arguments(split, engine=engine, workers=2)],
            cwd=PROJECT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf8')
            for split in tool.SPLITS]
        for split, process in zip(tool.SPLITS, running):
            out, err = process.communicate(timeout=300)
            self.assertEqual(process.returncode, 0, err)
            lines = [json.loads(line) for line in out.splitlines()]
            self.assertEqual(len(lines), len(self.study.reference_jobs(split))+1)
            self.assertEqual(lines[-1]['split'], split)
        self.assertEqual(tree(self.base), self.golden)

    def test_other_partitions_are_not_offered(self):
        for split in ('test', 'league', 'qualification', 'update-1'):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                self.call(split)
            self.assertEqual(caught.exception.code, 2)
            with self.assertRaisesRegex(ValueError, 'only train'):
                tool.prepare(self.home, split, plan=self.plan, engine=self.engine, profile=self.profile)
        self.refuse('worker', workers=0)
        self.assertFalse((self.home/'reference').exists())

    def test_plan_and_profile_must_be_the_frozen_ones(self):
        other = fixture_plan(self.book)
        other['max_ece'] /= 2
        plan = self.base.parent/'plan.json'
        plan.write_text(json.dumps(other), encoding='utf8')
        self.refuse('different: plan$', plan=plan)
        profile = self.base.parent/'profile'
        shutil.copytree(self.profile, profile)
        rules = dict(self.rules, label='edited')
        (profile/'match.rules.json').write_text(json.dumps(rules), encoding='utf8')
        # A plan that names its engine names its profile too, and is refused before the comparison.
        self.refuse('different: .*rules' if self.earlier else 'frozen for other rules', profile=profile)
        (profile/'combined.json').unlink()
        self.refuse('combined.json', profile=profile)

    def test_engine_must_be_the_imported_and_the_frozen_one(self):
        self.refuse('invalid AOE2_sim', engine=self.profile)
        copy = self.base.parent/'copy'
        shutil.copytree(self.engine/'sim', copy/'sim', ignore=shutil.ignore_patterns('__pycache__'))
        self.refuse('was imported from', engine=copy)
        # Another revision, loaded properly in its own process.
        with (copy/'sim'/'match.py').open('a', encoding='utf8') as f:
            f.write('\n# another revision\n')
        before = tree(self.base)
        done = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-m', 'tools.loop_reference',
                               *self.arguments(engine=copy)], cwd=PROJECT, env=dict(os.environ, PYTHONPATH=''),
                              capture_output=True, text=True, encoding='utf8', timeout=120)
        self.assertEqual((done.returncode, done.stdout), (1, ''))
        self.assertRegex(done.stderr, 'reference refused, nothing written: ValueError: '+(
            'a plan without an engine belongs to an earlier simulator' if self.earlier else
            'needs AOE2_sim a4d23fc2, the loaded simulator differs in kernel, build'))
        self.assertEqual(tree(self.base), before)

    def test_engine_is_first_on_the_path(self):
        with patch.object(sys, 'path', ['elsewhere', *sys.path]):
            tool.use_engine(self.engine)
            self.assertEqual(sys.path[0], str(self.engine))

    def test_folder_and_protocol_must_match(self):
        renamed = self.base/('synthetic-'+'0'*16)
        shutil.copytree(self.home, renamed)
        self.refuse('belongs in', home=renamed)
        outside = self.base.parent/'snapshots'/self.home.name
        shutil.copytree(self.home, outside)
        self.refuse('directly inside rl-loop', home=outside)
        self.refuse('no frozen protocol', home=self.base/'synthetic')
        path = self.home/'protocol.json.gz'
        protocol = archive.read(path)
        path.write_bytes(path.read_bytes()[:-20])
        self.refuse('refused')
        path.unlink()
        self.refuse('no frozen protocol')
        archive.write(path, dict(protocol, reward='older'))
        self.refuse('different: reward$')

    def test_every_reservation_must_be_present_and_exact(self):
        group = self.study.seeds['league']
        path = self.base/'openings'/f'{group[-1]}.json.gz'
        record = archive.read(path)
        self.assertEqual(record['test_owner'], self.study.id)
        path.unlink()
        self.refuse('missing opening')
        archive.write(path, dict(record, test_owner='0'*64))
        self.refuse('digest mismatch')

    def test_custom_controllers_stay_with_the_main_command(self):
        path = self.home/'protocol.json.gz'
        protocol = archive.read(path)
        learned = dict(protocol['entries'], extra=entry('past-model', 'checkpoint', sha256='a'*64))
        for change in (dict(incumbent='a'*64), dict(entries=learned)):
            path.unlink()
            archive.write(path, dict(protocol, **change))
            self.refuse('main command')
        # An additional built-in style opponent is not the command line's pool either.
        entries = dict(builtin(), extra=entry('extra', 'visible-rule', scope='period'))
        custom = FixturesOnly(Study(fixture_plan(self.book), entries=entries, rules=self.rules, book=self.book),
                              self.base.parent/'custom'/'rl-loop')
        custom.freeze()
        self.refuse('different: entries, pool$', home=custom.home)


if __name__ == '__main__':
    unittest.main()

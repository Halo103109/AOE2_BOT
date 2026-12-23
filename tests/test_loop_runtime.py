"""Portable code kit and device parity, without Colab or any optimizer."""
from importlib.util import find_spec, module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from loop_cases import SIM, REFERENCE, micro, scenario
from training.loop import archive
from training.loop.protocol import digest


def load_tool(name):
    spec = spec_from_file_location(name, Path(__file__).resolve().parents[1]/'tools'/f'{name}.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runtime = load_tool('loop_runtime')
device = load_tool('loop_device')


class Runtime(unittest.TestCase):
    def kit(self, tmp):
        contents = {
            'AOE2_BOT/training/loop/__main__.py': b'code\n',
            'AOE2_BOT/tools/project_data.py': b'data\n',
            'AOE2_sim/sim/session/__init__.py': b'simulator\n',
        }
        rules = {'schema': 'fixture'}
        book = {'start': [], 'landscape': {'safe_radius': 6}}
        opening = {'add': [['range', .5, -.5]], 'safe_radius': 8, 'book': digest(book)}
        design = dict(book, start=opening['add'], landscape={'safe_radius': 8})
        engine = digest(dict(sim=runtime._tree(contents, 'AOE2_sim/sim/'),
                             loop=runtime._tree(contents, 'AOE2_BOT/training/loop/')))
        record = dict(engine=engine, plan={'name': 'tiny', 'opening': opening}, rules=rules,
                      book=design, profile={'book': digest(design)})
        study = tmp/('tiny-'+digest(record)[:16])
        archive.write(study/'protocol.json.gz', record)
        (tmp/'match.rules.json').write_text(json.dumps(rules), encoding='utf8')
        (tmp/'combined.json').write_text(json.dumps(book), encoding='utf8')
        (tmp/'.env').write_bytes(b'not delivered')
        def read_repo(repo, revision, paths):
            for key, value in contents.items():
                root, path = key.split('/', 1)
                if root == ('AOE2_BOT' if revision == 'b'*40 else 'AOE2_sim'):
                    yield path, value
        return contents, read_repo, dict(study=study, bot='b'*40, sim='a'*40, engine=tmp, profile=tmp)

    def test_kit_reproducible_and_no_working_copy(self):
        with TemporaryDirectory() as folder:
            tmp = Path(folder)
            files, source, args = self.kit(tmp)
            with patch.object(runtime, '_source', side_effect=source):
                report = runtime.runtime(**args, output=tmp/'a.zip')
                self.assertEqual(report, runtime.runtime(**args, output=tmp/'b.zip'))
                with ZipFile(tmp/'a.zip') as package:
                    self.assertEqual(set(package.namelist())-set(files), {
                        'AOE2_BOT/runtime-manifest.json', 'AOE2_BOT/build/sim-data/work-v1/combined.json',
                        'AOE2_BOT/build/sim-data/work-v1/match.rules.json',
                        'AOE2_BOT/experiments/learning/pilot.json'})
                with self.assertRaises(FileExistsError):
                    runtime.runtime(**args, output=tmp/'a.zip')
                (tmp/'combined.json').write_bytes(b'{}')
                with self.assertRaisesRegex(ValueError, 'source book'):
                    runtime.runtime(**args, output=tmp/'bad.zip')
                files['AOE2_BOT/training/loop/foreign.py'] = b'unknown'
                with self.assertRaisesRegex(ValueError, 'code does not match'):
                    runtime.runtime(**args, output=tmp/'bad.zip')
                self.assertFalse((tmp/'bad.zip').exists())

    def test_git_requires_full_pins(self):
        with patch.object(runtime.subprocess, 'check_output', side_effect=AssertionError('unexpected git')):
            for k in ('main', '-p', 'a'*39):
                with self.assertRaisesRegex(ValueError, 'full pinned'):
                    list(runtime._source('.', k, runtime.CORE))

    def test_first_ppo_exchange_is_explicit_and_pinned(self):
        with TemporaryDirectory() as folder:
            tmp = Path(folder)
            files, source, args = self.kit(tmp)
            policy = 'tools/loop_policy_handoff.py'

            def checkout(repo, rev, paths):
                if rev == 'c'*40:
                    return [(k, b'tool') for k in paths]
                return source(repo, rev, paths)

            with patch.object(runtime, '_source', side_effect=checkout):
                with self.assertRaisesRegex(ValueError, 'pinned tools'):
                    runtime.runtime(**args, output=tmp/'missing.zip', policy_handoff=True)
                for use in (False, True):
                    out = tmp/f'{use}.zip'
                    runtime.runtime(**args, output=out, tools='c'*40, policy_handoff=use)
                    with ZipFile(out) as bundle:
                        self.assertEqual('AOE2_BOT/'+policy in bundle.namelist(), use)
                        self.assertTrue(all('AOE2_BOT/'+k in bundle.namelist() for k in runtime.TOOLS))


@SIM
@unittest.skipUnless(find_spec('torch'), 'torch unavailable')
class Device(unittest.TestCase):
    def test_variable_action_slots_and_padding(self):
        from training.loop.rich import Structured, vocabulary
        rows = [micro(scenario(), subject=dict(kind='fixed', scope='period', extras=extras)).preview(1)
                for extras in ({}, {'combined': True})]
        model = Structured(8, vocabulary(rows), seed=41).export(REFERENCE)
        results = device.verify(rows, model, 'cpu')
        self.assertEqual((results['updates'], results['samples']), (0, 2))
        self.assertLess(results['decision_kl'], 1.e-5)
        self.assertLess(max(results['max_abs'].values()), 1.e-5)
        self.assertEqual(results['model'], digest(model))
        with self.assertRaisesRegex(ValueError, 'real choice'):
            device.verify([], model, 'cpu')

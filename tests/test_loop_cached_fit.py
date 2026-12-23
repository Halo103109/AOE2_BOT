"""An optional RAM budget must not affect any network input or training boundary."""
from importlib.util import find_spec
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from loop_cases import SIM
from test_loop_runtime import load_tool
from test_loop_study import FixturesOnly, fixture_plan
from training.loop import archive, data, shards, study
from training.loop.protocol import digest

tool = load_tool('loop_cached_fit')


class VerifiedReads(unittest.TestCase):
    def test_colab_defaults_to_read_only_with_runtime_plan(self):
        root = Path(__file__).resolve().parents[1]
        doc = json.loads((root/'training/loop/colab.ipynb').read_bytes())
        cells = [''.join(row['source']) for row in doc['cells'] if row['cell_type'] == 'code']
        with TemporaryDirectory() as folder:
            base = Path(folder).as_posix()
            plan = Path(folder)/'AOE2_BOT/experiments/learning/pilot.json'
            plan.parent.mkdir(parents=True)
            plan.write_bytes((root/'experiments/learning/screen-pilot-v3.json').read_bytes())
            identity = dict(study='a'*64, engine='b'*64, profile={})
            marker = Path(folder)/'AOE2_BOT/runtime-manifest.json'
            marker.write_text(json.dumps(dict(identity, files={})), encoding='utf8')
            for name in ('AOE2_BOT/training/loop/__main__.py', 'AOE2_sim/sim/session/__init__.py',
                         'AOE2_BOT/build/sim-data/work-v1/combined.json',
                         'AOE2_BOT/build/sim-data/work-v1/match.rules.json'):
                path = Path(folder)/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            with patch('subprocess.check_output', return_value=json.dumps(identity)) as get, \
                    patch('subprocess.run') as invoke, patch('builtins.print'):
                ctx = {}
                for cell in cells:
                    exec(compile(cell.replace('/content', base), 'colab.ipynb', 'exec'), ctx)
            self.assertEqual(ctx['PLAN'], plan)
            self.assertEqual(ctx['STAGE'], 'plan')
            self.assertEqual(ctx['TASKS'], ())
            self.assertEqual(get.call_count, 1)
            self.assertEqual(invoke.call_count, 1)
            self.assertIn('plan', get.call_args.args[0])
            self.assertIn('status', invoke.call_args.args[0])
            self.assertFalse(ctx['DATA'].exists())

    def test_reuse_checks_bytes_and_disallows_mutation(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'shard.json.gz'
            src = dict(results=[dict(parts=[True, -0., 1, 'x', None])])
            key = archive.write(path, src)
            cache = tool.Cache(2**20)
            with self.assertRaisesRegex(ValueError, 'digest'):
                cache.read(path, '0'*64)
            self.assertEqual(cache.stats()['cached'], 0)
            value = cache.read(path, key)
            self.assertEqual(digest(value), key)
            self.assertIs(value, cache.read(path, key))
            with self.assertRaises(TypeError):
                value['results'][0]['parts'][2] = 10
            with self.assertRaises(TypeError):
                value['results'][0].update(added=True)
            with self.assertRaises(TypeError):
                value['results'].append('unexpected')
            self.assertEqual(digest(cache.read(path, key)), key)
            # Even an equal-sized replacement must be detected.
            payload = path.read_bytes()
            path.write_bytes(payload[:-1]+bytes([payload[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, 'changed'):
                cache.read(path, key)

    def test_small_budget_uses_original_seal_checks(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'shard.json.gz'
            key = archive.write(path, {'samples': list(range(30))})
            for budget in (0, path.stat().st_size):
                progress = []
                cache = tool.Cache(budget, progress.append)
                with patch.object(tool, '_freeze', wraps=tool._freeze) as wrap:
                    a = cache.read(path, key)
                    a.clear()
                    self.assertEqual(cache.read(path, key), archive.read(path))
                    self.assertEqual(wrap.call_count, int(budget > 0))
                self.assertEqual([p['stage'] for p in progress], ['reading'])
                self.assertEqual(cache.stats(), dict(budget=budget, reads=2, hits=0, bytes=0, cached=0))
            with self.assertRaises(ValueError):
                tool.Cache(-1)
            with self.assertRaisesRegex(ValueError, 'part key'):
                cache.read(path, '../source')


@SIM
class FitParity(unittest.TestCase):
    def test_index_order_and_synthetic_boundary(self):
        with TemporaryDirectory() as folder:
            run = FixturesOnly(study.Study(fixture_plan()), folder)
            run.freeze()
            run._reference('train')
            cache = tool.Cache(32*2**20)
            fast = tool.CachedFit(run.study, folder, cache=cache)
            for task in ('clone', 'value'):
                source = run._dataset('train', task)
                copy = fast._dataset('train', task)
                self.assertEqual(shards.dataset_id(copy), shards.dataset_id(source))
                self.assertEqual(data.validate(copy), data.validate(source))
                rows = lambda ds: list(shards.batches(ds['rows'], 3, Random('same shuffle')))
                self.assertEqual(digest(rows(copy)), digest(rows(source)))
                with self.assertRaises(ValueError):
                    data.validate(copy, for_fit=True)
            self.assertGreater(cache.stats()['hits'], 0)
            self.assertLessEqual(cache.used, cache.limit)

    @unittest.skipUnless(find_spec('torch'), 'torch unavailable')
    def test_same_objective_and_gradients(self):
        import torch
        from training.loop.rich import Structured, vocabulary
        with TemporaryDirectory() as folder:
            run = FixturesOnly(study.Study(fixture_plan()), folder)
            run.freeze()
            run._reference('train')
            source = run._dataset('train', 'clone')
            a = list(source['rows'])
            b = list(tool.CachedData(source, tool.Cache(16*2**20))['rows'])
            net = Structured(8, vocabulary(a), seed=53)

            def gradients(rows):
                net.zero_grad(set_to_none=True)
                loss = net.objective('clone', rows)
                loss.backward()
                return loss.item(), [x.grad.clone() for x in net.parameters() if x.grad is not None]

            x, grads = gradients(a)
            y, cached = gradients(b)
            self.assertEqual(x, y)
            self.assertTrue(grads and all(torch.equal(i, j) for i, j in zip(grads, cached, strict=True)))

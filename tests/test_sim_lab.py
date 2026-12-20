import ast
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.sim_lab import __main__ as lab, learning, notebook
from training.sim_lab.environment import HIDDEN, WITHDRAW, observe



def missing_from_allow_list(root, listed):
    """Sim modules imported (at any depth, lazily included) or JSON read via with_name() by
    the listed sim sources that are not themselves on the allow-list."""
    missing = set()
    for name in sorted(n for n in listed if n.startswith("sim/") and n.endswith(".py")):
        tree = ast.parse((root / name).read_text(encoding="utf8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                targets = [node.module] if node.module else [a.name for a in node.names]
                for target in targets:
                    first = target.split(".")[0]
                    if (root / "sim" / (first + ".py")).is_file() and f"sim/{first}.py" not in listed:
                        missing.add(f"sim/{first}.py")
                    elif (root / "sim" / first).is_dir() and f"sim/{first}/__init__.py" not in listed:
                        missing.add(f"sim/{first}/")
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr == "with_name" and node.args
                  and isinstance(node.args[0], ast.Constant) and str(node.args[0].value).endswith(".json")
                  and f"sim/{node.args[0].value}" not in listed):
                missing.add(f"sim/{node.args[0].value}")
    return sorted(missing)

class SimLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.output = Path(tmp.name).resolve()/'build/study-inputs'
        mock = patch.object(lab, 'OUTPUT', cls.output)
        mock.start()
        cls.addClassCleanup(mock.stop)
        cls.name = 'example-01'
        cls.folder = cls.output/cls.name
        cls.partial = lab.operate('start', cls.name)
        cls.initial = lab.checkpoint_path(cls.folder, 1).read_bytes()
        cls.completed = lab.operate('resume', cls.name)
        cls.receipt = json.loads((cls.folder/'receipt.json').read_bytes())
        cls.plan = lab.settings()
        cls.stages = [json.loads(lab.checkpoint_path(cls.folder, i).read_bytes())
                      for i in range(cls.plan['rounds']+1)]

    def copy(self):
        name = self._testMethodName
        folder = self.output/name
        shutil.copytree(self.folder, folder)
        return name, folder

    def test_notebook_matches_generator_and_contains_no_saved_outputs(self):
        self.assertEqual(notebook.text(), notebook.TARGET.read_text(encoding='utf8'))
        doc = notebook.notebook()
        code = []
        for item in doc['cells']:
            if item['cell_type'] == 'code':
                text = ''.join(item['source'])
                ast.parse(text)
                self.assertIsNone(item['execution_count'])
                self.assertEqual(item['outputs'], [])
                code.append(text)
        for phrase in ('http:', 'https:', 'colab.', 'pickle', 'pip install', 'shell=True'):
            self.assertNotIn(phrase, '\n'.join(code))
        self.assertIn("lab('verify')", code[-1])

    def test_round_resume_equals_uninterrupted_replay(self):
        self.assertEqual((self.partial['round'], self.partial['phase']), (1, 'checkpoint'))
        self.assertEqual(lab.checkpoint_path(self.folder, 1).read_bytes(), self.initial)
        self.assertEqual(self.completed['phase'], 'smoke_complete')
        replay = lab.operate('verify', self.name)
        self.assertTrue(replay['replay_equal'])
        self.assertEqual(replay['sha256'], self.completed['sha256'])
        self.assertEqual(lab.operate('resume', self.name), self.completed)
        self.assertRaises(FileExistsError, lab.operate, 'start', self.name)
        self.assertRaises(ValueError, lab.operate, 'resume', self.name, 0)
        self.assertRaises(ValueError, lab.operate, 'start', 'bad-stage', 9999)
        self.assertFalse((self.output/'bad-stage').exists())

    def test_saved_sources_run_in_an_isolated_tree(self):
        # This new fixture consists solely of our own just-generated, checked sources.
        source = self.folder/'source'
        manifest = json.loads((self.folder/'manifest.json').read_bytes())
        for name, expected in manifest['source'].items():
            self.assertEqual(lab.digest((source/name).read_bytes()), expected)
        reply = subprocess.check_output(
            [sys.executable, '-B', '-m', 'training.sim_lab', 'status', self.name], cwd=source)
        self.assertEqual(json.loads(reply)['sha256'], self.completed['sha256'])

    def test_training_and_diagnostics_separate_mirrored_families(self):
        cases = self.plan['families']
        train = {f['id'] for f in cases if f['split'] == 'train'}
        diagnostic = {f['id'] for f in cases if f['split'] == 'diagnostic'}
        self.assertFalse(train & diagnostic)
        self.assertEqual(len(cases), len({f['seed'] for f in cases}))
        frozen = json.loads((lab.ROOT/'experiments/sim-calibration/protocol-v1.json').read_bytes())
        self.assertFalse({s[2] for s in frozen['layouts']} & {s['seed'] for s in cases})
        training = (self.folder/'train.jsonl').read_bytes()
        rows = [json.loads(r) for r in training.splitlines()]
        self.assertEqual(lab.digest(training), self.receipt['data_sha256'])
        self.assertEqual(len(rows), self.receipt['transitions'])
        self.assertEqual({(r['family'], r['reverse']) for r in rows}, {(k, d) for k in train for d in [False, True]})
        for row in rows:
            obs = row['obs']
            self.assertEqual(set(obs), {'state', 'own_hp_bp', 'enemy', 'distance'})
            if obs['state'] == HIDDEN:
                self.assertIsNone(obs['enemy'])
                self.assertIsNone(obs['distance'])
                self.assertEqual(row['action'], WITHDRAW)
        evaluation = json.loads((self.folder/'evaluation.json').read_bytes())
        for results in evaluation.values():
            self.assertEqual({r['family'] for r in results}, diagnostic)
            for episode in results:
                steps = episode['transitions']
                self.assertEqual(sum(t['reward_bp'] for t in steps), episode['score_bp'])
                self.assertEqual(episode['score_bp'], episode['enemy_loss_bp']-episode['own_loss_bp'])
                self.assertIsNone(steps[-1]['next_obs'])

    def test_observation_never_reads_hidden_truth(self):
        from types import SimpleNamespace
        hero = SimpleNamespace(hp=100, pos=(4, 6))
        view = SimpleNamespace(own=[hero], visible=[], allies=[1])
        state = observe(view, self.plan['teacher'], 100)
        self.assertEqual(state, dict(state=HIDDEN, own_hp_bp=10000, enemy=None, distance=None))
        self.assertEqual(learning.teacher(state['state']), WITHDRAW)

    def test_teacher_warm_start_and_actual_updates(self):
        initial = self.stages[0]
        for episode in initial['logs']['teacher']:
            for row in episode['transitions']:
                s = row['obs']['state']
                self.assertEqual(learning.teacher(s), row['action'])
                if s != HIDDEN:
                    self.assertEqual(initial['state']['q'][s][row['action']], self.plan['q']['prior_bp'])
        self.assertNotEqual(initial['state']['q'], self.stages[-1]['state']['q'])
        changes = []
        for before, current in zip(self.stages, self.stages[1:]):
            self.assertEqual(before['sha256'], current['previous'])
            q = deepcopy(before['state']['q'])
            cfg = self.plan['q']
            for episode in current['logs']['q']:
                for item in episode['transitions']:
                    s, a = item['obs']['state'], item['action']
                    nxt = item['next_obs']
                    value = 0 if nxt is None else q[nxt['state']][learning.greedy(q, nxt['state'])]
                    target = item['reward_bp']+cfg['gamma']*value
                    self.assertEqual(item['q_update']['before'], q[s][a])
                    q[s][a] = round(q[s][a]+cfg['alpha']*(target-q[s][a]), 6)
            self.assertEqual(q, current['state']['q'])
            evo = current['logs']['evolution']
            old = before['state']['population']
            self.assertEqual(old, [item['genome'] for item in evo['candidates']])
            for candidate in evo['candidates']:
                self.assertEqual(candidate['fitness'], sum(e['score_bp'] for e in candidate['episodes']))
            new = [old[i] for i in evo['elites']]
            self.assertEqual(current['state']['champion'], new[0])
            for child in evo['lineage']:
                a, b = child['parents']
                split = child['split']
                genome = old[a][:split] + old[b][split:]
                for j in child['mutations']:
                    genome[j] = 1-genome[j]
                    changes.append(j)
                new.append(genome)
            self.assertEqual(new, current['state']['population'])
        self.assertTrue(changes)

    def test_withdrawal_controls_and_cost_disagreement_are_reported(self):
        checks = self.receipt['controls']
        self.assertEqual(checks['positive_always_withdraw'], 0)
        self.assertEqual(checks['false_withdrawals']['always_withdraw'], 2)
        self.assertEqual(checks['false_withdrawals']['always_attack'], 0)
        self.assertEqual(checks['false_withdrawals']['q_learning'], 0)
        self.assertEqual(checks['false_withdrawals']['evolution'], 0)
        self.assertEqual(checks['positive_score_negative_value']['evolution'], 2)
        self.assertFalse(self.receipt['publishable_policy'])
        self.assertFalse(self.receipt['calibrated'])
        self.assertEqual(self.receipt['native_trials'], 0)

    def test_published_validation_has_only_summary_and_named_digests(self):
        data = json.loads((lab.ROOT/'experiments/sim-lab/smoke-v1.json').read_bytes())
        self.assertEqual(lab.digest(lab.encoded(data['receipt'])), data['receipt_sha256'])
        self.assertEqual(data['receipt']['transitions'], sum(data['transition_counts'].values()))
        self.assertTrue(data['verification']['uninterrupted_equals_resumed'])
        self.assertTrue(data['verification']['notebook_equals_cli'])
        self.assertEqual(data['receipt']['purpose'], 'pipeline_smoke_only')
        if self.receipt['source_sha256'] == data['receipt']['source_sha256']:
            self.assertEqual(self.receipt, data['receipt'])

    def test_reject_checkpoint_edits_and_missing_rounds(self):
        name, folder = self.copy()
        path = lab.checkpoint_path(folder, 1)
        bad = json.loads(path.read_bytes())
        bad['state']['q'][0][1] += 10
        path.write_bytes(lab.encoded(bad))
        self.assertRaises(ValueError, lab.operate, 'resume', name)
        path.rename(folder/'interrupted')
        self.assertRaises(ValueError, lab.operate, 'resume', name)

    def test_reject_data_and_source_tampering(self):
        name, folder = self.copy()
        (folder/'train.jsonl').write_bytes(b'wrong')
        self.assertRaises(ValueError, lab.operate, 'status', name)
        (folder/'source/sim/reference.json').write_bytes(b'wrong')
        self.assertRaisesRegex(ValueError, 'source or configuration', lab.operate, 'resume', name)

    def test_resume_interrupted_export_without_rewriting_stages(self):
        name, folder = self.copy()
        (folder/'receipt.json').rename(folder/'unfinished')
        (folder/'train.jsonl').rename(folder/'before-restore')
        self.assertEqual(lab.operate('resume', name), self.completed)
        self.assertEqual((folder/'train.jsonl').read_bytes(), (folder/'before-restore').read_bytes())
        self.assertEqual((folder/'receipt.json').read_bytes(), (folder/'unfinished').read_bytes())

    def test_source_allow_list_is_closed_under_imports_and_default_json(self):
        listed = set(lab.SOURCES)
        self.assertEqual(missing_from_allow_list(lab.ROOT, listed), [])
        self.assertTrue({'sim/systems.py', 'sim/relations.py', 'sim/civilizations.py'} <= listed)
        self.assertFalse({'sim/standard.json', 'sim/openings.json'} & listed)  # not read here

    def test_local_path_boundary_and_new_status(self):
        for name in ('', '..', '../bad', 'a/b', 'abc.xyz', 'a:b', 'CON', 'A'*65):
            self.assertRaises(ValueError, lab.local_path, name)
        self.assertEqual(lab.operate('status', 'unused'), {'phase': 'new'})
        self.assertFalse((self.output/'unused').exists())

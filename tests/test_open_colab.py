"""The hardware report and the notebook of the formal study. No GPU, network, download or fit."""
from contextlib import redirect_stdout
import io
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from training.loop import pool
from training.loop.protocol import digest, encode, sealed

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/'training/open_data/colab.ipynb'
_spec = spec_from_file_location('loop_hardware', ROOT/'tools/loop_hardware.py')
tool = module_from_spec(_spec)
_spec.loader.exec_module(tool)
GIB = tool.GIB
LEARNER = dict(device='cuda', batch=256)


def machine(*, ram=12, cpu=2, gpu=(15, 0), torch='2.8.0+cu126', cuda=True, disk=60):
    return dict(cpu=dict(logical=cpu, usable=cpu), memory=dict(total=13*GIB, available=ram*GIB),
                gpus=[dict(name='T4', driver='x', total=gpu[0]*GIB, used=gpu[1]*GIB)] if gpu else [],
                torch=dict(version=torch, cuda='12.6', cuda_available=cuda), disk=dict(free=disk*GIB))


class HardwareTests(unittest.TestCase):
    def test_the_scarcest_resource_limits_the_heads(self):
        for found, parallel, by in ((machine(), 2, ['cpu']), (machine(cpu=8), 3, ['heads', 'memory']),
                                    (machine(cpu=8, ram=6), 1, ['memory']), (machine(cpu=8, ram=50, gpu=(6, 0)), 2, ['gpu'])):
            got = tool.advice(found, learner=LEARNER)
            self.assertEqual((got['start'], got['parallel_heads'], got['limited_by']), (True, parallel, by))
            # The registered batch is never tuned to a machine, and there is never a second session.
            self.assertEqual((got['batch'], got['gpu_sessions']), (dict(registered=256, use=256, fixed=True), 1))
        self.assertEqual(tool.advice(machine(cpu=8), ['value'], LEARNER)['parallel_heads'], 1)

    def test_every_lack_speaks_against_a_start(self):
        for found, reason in ((machine(gpu=None), 'no-cuda'), (machine(cuda=False), 'no-cuda'), (machine(torch=None), 'no-torch'),
                              (machine(gpu=(15, 5)), 'gpu-in-use'), (machine(gpu=(2, 0)), 'too-little-gpu'),
                              (machine(ram=3), 'too-little-memory'), (machine(disk=1), 'little-disk'),
                              (dict(machine(), memory=dict(total=None, available=None)), 'memory-unknown')):
            got = tool.advice(found, learner=LEARNER)
            self.assertEqual((got['start'], got['parallel_heads']), (False, 0))
            self.assertIn(reason, got['against'])
        # A study registered for the CPU, as the referee is, asks for no GPU.
        self.assertTrue(tool.advice(machine(gpu=None, cuda=False), learner=dict(device='cpu', batch=4))['start'])

    def test_real_values_are_read_without_any_gpu_tool(self):
        with patch.object(tool.subprocess, 'run', side_effect=FileNotFoundError), redirect_stdout(io.StringIO()) as text:
            self.assertEqual(tool.main(['--path', str(ROOT)]), 0)
        got = json.loads(text.getvalue())
        self.assertGreater(got['cpu']['logical'], 0)
        self.assertGreater(got['disk']['free'], 0)
        self.assertEqual((got['gpus'], got['advice']['start']), ([], False))
        reply = NS(stdout='Tesla T4, 550.54.15, 15360, 3\n')
        with patch.object(tool.subprocess, 'run', return_value=reply):
            self.assertEqual(tool.gpus(), [dict(name='Tesla T4', driver='550.54.15', total=15360 << 20, used=3 << 20)])
        for broken in (NS(stdout='No devices were found'), subprocess.TimeoutExpired('nvidia-smi', 30)):
            with patch.object(tool.subprocess, 'run', side_effect=[broken]):
                self.assertEqual(tool.gpus(), [])

    def test_a_container_limit_counts(self):
        with TemporaryDirectory() as path:
            limit, used = Path(path)/'max', Path(path)/'used'
            used.write_text(str(GIB))
            for text, total in (('max', None), (str(2*GIB), 2*GIB)):
                limit.write_text(text)
                with patch.object(tool, 'LIMITS', (limit,)), patch.object(tool, 'USED', (used,)):
                    got = tool.memory()
                if total and got['total'] is not None:
                    self.assertEqual(got['total'], total)
                    self.assertLessEqual(got['available'], GIB)


class NotebookTests(unittest.TestCase):
    """Runs the real cells below a temporary folder. Every command is caught instead of started."""
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.cells = [''.join(c['source']) for c in json.loads(NOTEBOOK.read_bytes())['cells'] if c['cell_type'] == 'code']
        self.body = dict(kind='open-formal', folder='open-reference-v1-'+'a'*16, study='a'*64, heads=['value'],
                         code=dict(commit='b'*40), engine=dict(revision='c'*40))

    def upload(self):
        (self.base/'sent').mkdir()
        (self.base/'sent/handoff.json').write_bytes(encode(sealed(self.body)))
        return digest(self.body)

    def run_all(self, *, status='READY', start=True, **settings):
        asked = []

        def run(command, **kwargs):
            asked.append([str(c) for c in command])
            out = dict(status=status, advice=dict(start=start, against=['no-cuda'], parallel_heads=1), torch=dict(version='t'))
            return NS(returncode=0 if status == 'READY' else 3, stdout=json.dumps(out))
        ctx, typed = dict(TYPED=settings), 'SAVE = FINISHED = None'
        self.assertEqual(self.cells[0].count(typed), 1)
        with patch('subprocess.run', run), patch('subprocess.check_output', side_effect=['b'*40, 'c'*40]), \
                redirect_stdout(io.StringIO()):
            for cell in self.cells:     # settings are what a person types into the first cell
                cell = cell.replace("Path('/content')", f'Path({str(self.base)!r})').replace(
                    typed, typed+'; globals().update(TYPED)')
                exec(compile(cell, 'colab.ipynb', 'exec'), ctx)
        return [' '.join(a) for a in asked]

    def test_run_all_with_the_defaults_starts_nothing(self):
        self.assertEqual(self.run_all(), [])
        self.assertEqual(list(self.base.iterdir()), [])
        self.upload()
        with self.assertRaisesRegex(AssertionError, 'seal'):      # an uploaded index is never trusted without its seal
            self.run_all()

    def test_each_stage_has_a_switch_and_only_the_last_one_fits(self):
        seal = self.upload()
        quiet = self.run_all(SEAL=seal, GET_CODE=True, HARDWARE=True, RESTORE=True, CHECK=True, HEADS=('value',))
        self.assertEqual([c for c in quiet if ' fit' in c or 'loop_device' in c], [])
        self.assertEqual(sum('git clone' in c for c in quiet), 2)
        self.assertTrue(any('loop_open_transfer restore' in c and seal in c for c in quiet))
        full = self.run_all(SEAL=seal, HEADS=('clone', 'value'), START_FIT='a'*16)
        self.assertEqual(['loop_hardware', 'loop_open_transfer', 'loop_device', 'loop_open_study'],
                         [next(n for n in ('loop_hardware', 'loop_open_transfer', 'loop_device', 'loop_open_study') if n in c)
                          for c in full])
        self.assertIn('fit --heads clone value --parallel-heads 1', full[-1])

    def test_a_fit_needs_the_study_the_heads_the_machine_and_the_gate(self):
        seal = self.upload()
        good = dict(SEAL=seal, HEADS=('value',), START_FIT='a'*16)
        for changes, reason in ((dict(START_FIT='yes'), '研究编号不符'), (dict(HEADS=()), '列出要拟合的头'),
                                (dict(HEADS=('referee',)), '列出要拟合的头'), (dict(PARALLEL=2), '并行头数超过建议'),
                                (dict(start=False), 'no-cuda'), (dict(status='HELD'), '已拒绝')):
            with self.subTest(reason), self.assertRaisesRegex(AssertionError, reason):
                self.run_all(**{**good, **changes})

    def test_notebooks_do_not_change_the_registered_producer(self):
        """A producer is named after .py and .json files. The notebooks stay outside, so recorded games keep their name."""
        with patch.object(Path, 'read_bytes', autospec=True, side_effect=Path.read_bytes) as opened:
            pool._tree(ROOT/'training')
        self.assertFalse([c for c in opened.call_args_list if str(c.args[0]).endswith('.ipynb')])


if __name__ == '__main__':
    unittest.main()

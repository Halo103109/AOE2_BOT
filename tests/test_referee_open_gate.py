"""The preregistered formal study at every entry that really plays or fits, not only at its own tool.

The real older commands and functions are called on real frozen metadata. A sentinel stands where a game or
an optimizer would start. Worlds only let the clock run. Nothing is simulated or fitted.
"""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from tests import still_engine, test_open_study as base
from tests.loop_cases import SIM, siege_profile
from training.loop import __main__ as loop_cli, archive, engines
from training.loop.experiment import Experiment
from training.loop.protocol import digest
from training.open_data import admission, gate, proofs, sheet as sheets
from training.referee_data import joint
from training.referee_value import study as referee

ROOT, tool = base.ROOT, base.tool


class Reached(Exception):
    """The game or the optimizer behind the gate would have started."""


def reached(*_, **__):
    raise Reached


def tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in Path(root).rglob('*') if p.is_file()}


def optimizers():
    """Modules in place of torch and both learners. Every fit in them is the sentinel."""
    learner = ModuleType('learner')
    learner.fit, learner.combine, learner.InsufficientSupport = reached, reached, type('InsufficientSupport', (ValueError,), {})
    learner.Fit = dict
    torch = ModuleType('torch')
    torch.cuda = NS(is_available=lambda: True, init=lambda: None)
    return patch.dict(sys.modules, {'torch': torch, 'training.loop.learner': learner,
                                    'training.referee_value.learner': learner})


@SIM
class EntryTests(base.World):
    def setUp(self):
        super().setUp()
        self.use(1)
        self.enterContext(optimizers())
        self.enterContext(patch.object(sys, 'path', list(sys.path)))
        self.data = self.root/'data/training/rl-loop'
        self.home = None

    def formal(self, mode=sheets.PARENTS):
        """The plan as a file, as anybody can write it out of a frozen protocol."""
        path = self.root/f'formal-{mode}.json'
        path.write_text(json.dumps(sheets.formal(self.sheet, self.cells[0], mode)), encoding='utf8')
        return str(path)

    def loop(self, stage, *args, plan=None):
        with redirect_stdout(io.StringIO()):
            loop_cli.main([stage, '--plan', plan or self.formal(), *self.shared, '--data-root', str(self.root/'data'), *args])

    def pilot(self, stage, plan=None):
        with redirect_stdout(io.StringIO()):
            tool.pilot.main([stage, '--plan', plan or self.formal(), *self.shared, '--data-root', str(self.root/'data')])

    def run_of(self, plan):
        return Experiment(tool.pilot.reference.build(Path(plan), self.shared[3]), self.data)

    def refused(self, reason, *calls):
        """Every call is refused for this reason, before a game, an optimizer or a file."""
        before = tree(self.data)
        with patch.object(archive, 'play', reached):
            for i, call in enumerate(calls):
                with self.subTest(call=i), self.assertRaisesRegex(ValueError, reason):
                    call()
        self.assertEqual(tree(self.data), before)

    def every_entry(self, plan):
        """All commands and functions that play or fit a study without the tool of the sheet."""
        run = self.run_of(plan)
        steps = dict.fromkeys(('sample', 'fit-policy', 'audit', 'update'), ('--step', '1'))
        steps['promote'] = ('--reason', 'x')
        stages = ('freeze', 'preview', 'reference', 'fit', 'cycle', 'qualify', 'assess', 'challenge', 'optimize')
        return [*(lambda s=s: self.loop(s, *steps.get(s, ()), plan=plan) for s in (*stages, *steps)),
                lambda: self.pilot('freeze', plan), run.freeze, run.reference, run.fit_heads, run.cycle,
                lambda: run._reference_games('train'), lambda: run._reference('test'),
                lambda: run._record(run.home/'policy', run.study.pool(), run.study.policy_jobs(1)),
                *(lambda t=t: run._fit(run.home/'heads', dict(task=t)) for t in ('clone', 'value', 'q', 'ppo'))]

    def select(self):
        self.call('freeze')
        self.assertEqual(self.finish(self.cells[0])['verdict']['parents']['status'], 'pass')

    def test_no_older_command_plays_or_fits_an_unregistered_formal_study(self):
        for mode in (sheets.PARENTS, sheets.FULL):
            self.refused('never selected', *self.every_entry(self.formal(mode)))
        self.assertFalse(self.data.exists())
        renamed = self.root/'renamed.json'
        renamed.write_text(json.dumps(dict(json.loads(Path(self.formal()).read_bytes()), name='mine', salt='mine')))
        self.refused('is not one of its studies|not a reference pilot plan', *self.every_entry(str(renamed)))
        self.select()
        # A selected study is still not a registered one, and nobody selected the other variant.
        for mode in (sheets.PARENTS, sheets.FULL):
            self.refused('never selected', *self.every_entry(self.formal(mode)))
        # The protocol, openings and order that the older commands used to write on their own change nothing.
        run = self.run_of(self.formal())
        with patch.object(gate, 'permit'):
            run.freeze()
        jobs = tool.pilot._jobs(run.study.frozen)
        code = archive.read(next(self.data.glob(self.cells[0]+'-*'))/'pilot/order.json.gz')['code']
        archive.write(run.home/'pilot/order.json.gz', dict(tool.pilot._order(run.study.frozen, jobs), code=code))
        self.refused('never selected', *self.every_entry(self.formal()), lambda: self.pilot('collect'),
                     lambda: self.pilot('replay'))
        # Nor does a selection made for another variant.
        step = dict(tool.decided(self.sheet, self.data), mode=sheets.FULL)
        path = run.home/'open'/gate.SELECTION
        archive.write(path, gate.selection(self.sheet, run.study.id, step, code))
        self.refused('selects another formal study', *self.every_entry(self.formal()))
        path.unlink()
        archive.write(path, gate.selection(self.sheet, run.study.id, tool.decided(self.sheet, self.data), code))
        self.refused('is not registered', self.loop_reference, run.fit_heads, run.cycle, lambda: self.pilot('collect'))

    def loop_reference(self):
        self.loop('reference')

    def test_a_registered_study_plays_everywhere_and_fits_only_admitted_heads(self):
        self.select()
        self.home = Path(self.call('freeze', '--part', 'formal')['home'])
        self.loop('freeze')
        self.pilot('freeze')
        with patch.object(archive, 'play', side_effect=Reached) as play:
            with self.assertRaises(Reached):
                self.loop_reference()
            self.assertEqual(play.call_count, 1)
            self.pilot('collect')       # it files the failed games and goes on
            self.assertGreater(play.call_count, 1)
        for failure in self.home.glob('reference/*/games/*/failed-*'):
            failure.unlink()
        self.loop('reference')
        run = self.run_of(self.formal())
        fits = [lambda: self.loop('fit', '--heads', 'value'), lambda: run.fit_heads(tasks=('value',)),
                lambda: run._fit(run.home/'x', dict(task='value'))]
        self.refused('no admission for value', *fits)
        # An admission that somebody wrote by hand is judged again from the data.
        heads = {k: dict(admitted=True, reasons=[]) for k in admission.HEADS}
        report = dict(study=run.study.id, heads=heads, admitted=list(admission.HEADS))
        path = self.home/'open/admission-forged.json.gz'
        archive.write(path, gate.admitted(report, admission.SEATS, None))
        self.refused('no longer holds: fit held: value: .*unproved-parents/train', *fits)
        path.unlink()
        self.check_referee(run)
        self.check_admitted(run, fits)
        self.check_lost_diagnosis(run, fits)

    def admitting(self, *names):
        judge = admission.judge

        def changed(*args, **kwargs):
            got = judge(*args, **kwargs)
            got['heads'].update({k: dict(admitted=True, reasons=[]) for k in names})
            return got
        return patch.object(admission, 'judge', changed)

    def check_admitted(self, run, fits):
        """Only the verdict is replaced. One admitted head opens no other, and the update of a policy needs clone."""
        with self.admitting('value'):
            with patch.object(tool.Experiment, 'fit_heads', return_value={}):
                self.call('fit', '--heads', 'value')
            for call in fits[2:]:
                with self.assertRaises(Reached):
                    call()
            with patch.object(Experiment, '_head_data', reached):
                for call in fits[:2]:
                    with self.assertRaises(Reached):
                        call()
            self.refused('no admission for clone', lambda: run._fit(run.home/'x', dict(task='clone')),
                         lambda: run._fit(run.home/'x', dict(task='ppo')), lambda: run.fit_heads(tasks=('clone', 'value')))
        self.refused('no longer holds', *fits)

    def check_referee(self, run):
        """The real fit function of the referee, with its own older reasons all satisfied."""
        frozen, folder = run.study.frozen, self.root/'g'

        def fit(home, plan=frozen['plan']):
            run = NS(
                collection=dict(plan=plan, study=digest(frozen)), _behind=(folder, home), root=self.root/'out',
                manifest=NS(synthetic=False, id='m'), plan=referee.load_plan(), proof='p', binding=lambda train: {},
                prepare=lambda: ([], {}, []), describe=lambda: dict(formal=dict(reasons=[])), _folder=lambda *a: self.root/'out',
                settings=lambda *a: None, outdated=lambda: [])
            run.admitted = lambda: referee.Study.admitted(run)
            return lambda: referee.Study.fit(run)
        def reports(home, folder):
            return tool.pilot.report(home), joint.report(home), tool.pilot.support.report(home), ['too-few-openings/train']
        with patch.object(gate._tool(), '_reports', reports):
            self.refused('fit held: referee: .*too-few-openings/train', fit(self.home))
            with self.admitting('clone', 'value', 'q'):         # the seats carry the referee as little
                self.refused('fit held: referee', fit(self.home))
            with self.admitting('referee'), self.assertRaises(Reached):
                fit(self.home)()
        self.refused('name it with --sources', fit(None))
        path = self.home/'open'/gate.REGISTRATION
        kept = path.read_bytes()
        path.unlink()
        self.refused('is not registered', fit(self.home), self.loop_reference)
        path.write_bytes(kept)
        ordinary = json.loads((ROOT/'experiments/learning/siege-hold-v2.json').read_bytes())
        with self.assertRaises(Reached):        # no sheet knows this plan, so its own older reasons decide alone
            fit(None, ordinary)()

    def check_lost_diagnosis(self, run, fits):
        """The fork proofs of the cell are part of the selection, also after the registration."""
        cell = next(self.data.glob(self.cells[0]+'-*'))
        self.call('replay', '--part', self.cells[0], '--max-games', '1')
        parent = next((cell/'pilot/replayed').iterdir())
        path = cell/'pilot/replayed-forks'/parent.name
        kept = path.read_bytes()
        path.write_bytes(parent.read_bytes())           # the reported mistake, byte for byte
        got = self.call('status')
        self.assertEqual((got['status'], got['next']), ('collecting', self.cells[0]))
        verdict = got['cells'][self.cells[0]]
        self.assertEqual((verdict['unproved'], verdict['parents']['status']), (1, 'open'))
        self.assertRegex(verdict['rejected_proofs'][0][1]['forks'], '^differs in branches.*role$')
        self.refused('selects another formal study, or none', self.loop_reference, *fits, run.freeze)
        with self.assertRaisesRegex(ValueError, 'selected no formal study yet'):
            self.call('collect', '--part', 'formal')
        with self.assertRaisesRegex(ValueError, 'is no proof of this game: differs in .*Look at it'):
            self.call('replay', '--part', self.cells[0], '--branches')
        path.write_bytes(kept)
        self.assertEqual(self.call('status')['status'], 'selected')


class OutsideTests(unittest.TestCase):
    def test_no_other_study_is_asked_anything(self):
        """Older plans pass at every stage without the tool, a file or a report."""
        with patch.object(gate, '_tool', side_effect=AssertionError('asked')):
            for path in sorted((ROOT/'experiments/learning').glob('*.json')):
                plan = json.loads(path.read_bytes())
                if plan['schema'] == base.study.SCHEMA:
                    run = NS(study=NS(config=plan, id='s'), base=Path('/none'), home=Path('/none/s'))
                    for stage in ('freeze', 'play', 'fit'):
                        self.assertIsNone(gate.permit(run, stage, ('clone', 'ppo')))
                    self.assertIsNone(gate.permit_referee(plan, 's', None, None))


OLD = '''
import io, json, sys
from contextlib import redirect_stdout
sys.path[:0] = sys.argv[1:4]
from still_engine import still
from importlib.util import module_from_spec, spec_from_file_location
from training.loop import engines
spec = spec_from_file_location('loop_open_study', sys.argv[2]+'/tools/loop_open_study.py')
tool = module_from_spec(spec); spec.loader.exec_module(tool)
engines.checkout = lambda *a: None
with still(end=306):
    for call in json.loads(sys.argv[4]):
        tool.main(call)
'''


@SIM
class EarlierProducerTests(unittest.TestCase):
    """The very code of PR83 freezes, plays and proves games of the first real cell. This code reads them."""
    def setUp(self):
        if engines.kernel() in engines.UNDECLARED:
            self.skipTest('the sheet names AOE2_sim a4d23fc2')
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        (self.root/'code').mkdir()
        (self.root/'helper').mkdir()
        self.revision, = (v['revision'] for v in proofs.EARLIER.values())
        made = subprocess.run(['git', 'archive', self.revision, 'training', 'tools', 'experiments/learning'], cwd=ROOT,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
        if made.returncode:
            self.skipTest('the producer commit is not in this clone')
        subprocess.run(['tar', '-x', '-C', str(self.root/'code')], input=made.stdout, check=True)
        shutil.copy(still_engine.__file__, self.root/'helper')
        self.engine = str(engines.package().parent)
        self.shared = ['--engine', self.engine, '--profile', str(siege_profile(self.root)),
                       '--data-root', str(self.root/'data')]
        self.sheet = sheets.load()
        self.cell = self.sheet['matrix']['cells'][0]['name']
        self.data = self.root/'data/training/rl-loop'

    def old(self, *calls):
        subprocess.run([sys.executable, '-I', '-S', '-B', '-c', OLD, self.engine, str(self.root/'code'),
                        str(self.root/'helper'), json.dumps([[*c, *self.shared] for c in calls])],
                       stdout=subprocess.DEVNULL, check=True)

    def found(self):
        got = tool.status(self.sheet, self.data)
        self.assertEqual((got['status'], got['next']), ('collecting', self.cell))
        v = got['cells'][self.cell]
        return v['played'], v['unproved'], v['rejected_proofs']

    def test_an_earlier_cell_is_read_proved_and_continued_only_by_its_own_code(self):
        part = ('--part', self.cell)
        self.old(('freeze',), ('collect', *part, '--max-games', '2'), ('replay', *part, '--branches', '--max-games', '1'),
                 ('replay', *part))
        before = tree(self.data)
        self.assertEqual(self.found(), (2, 1, []))
        home = next(self.data.glob(self.cell+'-*'))
        forks, = (home/'pilot/replayed-forks').iterdir()
        proof = archive.read(forks)
        self.assertEqual((proof['branches'], proof['probes'], len(proof)), (True, 1, 9))
        self.assertGreater(proof['forks'], 1)
        for stage in ('freeze', 'collect', 'replay'):
            with self.assertRaisesRegex(ValueError, f'frozen by revision {self.revision}, continue'):
                tool.main([stage, *(part if stage != 'freeze' else ()), *self.shared])
        self.assertEqual(tree(self.data), before)
        # The parent proof of the second game, filed as its fork proof: accepted before, refused now.
        wrong, = (p for p in (home/'pilot/replayed').iterdir() if p.name != forks.name)
        copy = forks.with_name(wrong.name)
        shutil.copyfile(wrong, copy)
        self.assertEqual(self.found(), (2, 1, [[2, dict(forks='differs in branches, forks')]]))
        copy.unlink()
        # Nothing here kept the original code from going on.
        self.old(('collect', *part, '--max-games', '1'), ('replay', *part, '--branches'))
        self.assertEqual(self.found(), (3, 0, []))
        after = tree(self.data)
        self.assertEqual({k: after[k] for k in before}, before)


if __name__ == '__main__':
    unittest.main()

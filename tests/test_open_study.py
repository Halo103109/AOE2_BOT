"""The preregistered open study: its sheet, its stopping rules, its heads and its commands.

Hand-written rows and reports, and a world where only the clock runs. No match is simulated and nothing
is fitted. Real games belong to the commands on Dot.
"""
from argparse import Namespace
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests import still_engine
from tests.loop_cases import SIM, siege_profile
from training.loop import archive, engines, pool, study
from training.loop.protocol import digest, encode, load
from training.open_data import admission, decision, gate, sheet as sheets
from training.referee_data import batches, collection, replay, schema, tasks

ROOT = Path(__file__).resolve().parents[1]
PLANS = ROOT/'experiments/learning'
_spec = spec_from_file_location('loop_open_study', ROOT/'tools/loop_open_study.py')
tool = module_from_spec(_spec)
_spec.loader.exec_module(tool)
SHEET = sheets.load()
CELLS = [c['name'] for c in SHEET['matrix']['cells']]
RULES = SHEET['matrix']['rules']


class SheetTests(unittest.TestCase):
    def test_all_studies_have_openings_of_their_own(self):
        mine = [sheets.cell(SHEET, n) for n in CELLS]+[sheets.formal(SHEET, CELLS[0], sheets.FULL)]
        seeds = [s for p in mine for group in study.assignments(p).values() for s in group]
        self.assertEqual(len(seeds), len(set(seeds)))
        others = 0
        for path in sorted(PLANS.glob('*.json')):
            p = json.loads(path.read_bytes())
            if p['schema'] == study.SCHEMA:
                theirs, salt = {s for g in study.assignments(p).values() for s in g}, p['salt']
            elif p['schema'].startswith('ab.loop.siege-course.'):
                theirs, salt = {*p.get('known', []), *range(p['first_seed'], p['first_seed']+100)}, p['salt']
            else:
                continue
            others += 1
            self.assertTrue(theirs.isdisjoint(seeds), path.name)
            self.assertNotIn(salt, {q['salt'] for q in mine})
        self.assertGreater(others, 8)
        # Neither may a public QA study or the first diagnosed opening come back as data.
        self.assertNotIn(2241001, seeds)

    def test_cells_are_pilots_and_differ_only_in_what_they_compare(self):
        old = json.loads((PLANS/'reference-pilot-v2.json').read_bytes())
        plans = [sheets.cell(SHEET, n) for n in CELLS]
        for p in plans:
            self.assertEqual(p['purpose'], study.PILOT)
            self.assertEqual({k for k in {*p, *old} if p.get(k) != old.get(k)}-{'cases'},
                             {'name', 'salt', 'first_seed', 'settings'})
            self.assertEqual({k for k in p['settings'] if p['settings'][k] != old['settings'][k]}, {'probes', 'alternatives'})
            self.assertEqual({k for k in p['cases'][0]['game'] if p['cases'][0]['game'][k] != old['cases'][0]['game'][k]},
                             {'limit_s'} if p['cases'][0]['game']['limit_s'] != 3000 else set())
            self.assertEqual(sheets.scale(p)['parents'], dict(train=32, dev=16, calibration=16))
            self.assertEqual(sheets.scale(p)['max_forks'], 288)
        self.assertEqual({(p['cases'][0]['game']['limit_s'], tuple(p['settings']['probes'])) for p in plans},
                         {(t, q) for t in (3000, 5400) for q in ((300, 900), (600, 1500))})

    def test_the_formal_study_keeps_every_existing_threshold(self):
        base = json.loads((PLANS/'siege-hold-v2.json').read_bytes())
        for name, mode, p in sheets.variants(SHEET):
            self.assertNotIn('purpose', p)
            self.assertEqual({k for k in {*p, *base} if p.get(k) != base.get(k)}-{'cases'},
                             {'name', 'salt', 'first_seed', 'settings', 'families'})
            self.assertEqual({k: p[k] for k in ('learner', 'gate', 'max_ece', 'policy')},
                             {k: base[k] for k in ('learner', 'gate', 'max_ece', 'policy')})
            self.assertEqual(sheets.scale(p)['max_forks'], 3840 if mode == sheets.FULL else 0)
            self.assertEqual(sheets.owner(p)[1:], (name, mode))
        need = json.loads((ROOT/'training/referee_value/plan-v2.json').read_bytes())['min_families']
        self.assertEqual(need, dict(train=100, dev=40, calibration=40, test=40))
        f = SHEET['formal']
        self.assertTrue(all(f['families'][s] > need[s] for s in sheets.SPLITS) and f['sealed_families'] >= need['test'])

    def test_a_changed_formal_plan_or_the_sheet_itself_is_no_study(self):
        plan = sheets.formal(SHEET, CELLS[0], sheets.FULL)
        for change in (dict(max_ece=.5), dict(first_seed=1), dict(purpose=study.PILOT)):
            self.assertIsNone(sheets.owner(dict(plan, **change)))
        with self.assertRaisesRegex(ValueError, 'unknown study contract'):
            study.Study(json.loads(sheets.DEFAULT.read_bytes()))
        for change, reason in ((lambda s: s['matrix']['cells'][1].update(first_seed=2251000), 'share a name, a salt'),
                               (lambda s: s['matrix']['cells'][1].update(first_seed=2251001), 'share an opening'),
                               (lambda s: s['matrix']['cells'][0].update(probes=[3000]), 'invalid diagnostic cell'),
                               (lambda s: s['formal'].update(note='x'), 'unknown open study sheet')):
            s = deepcopy(SHEET)
            change(s)
            with self.assertRaisesRegex(ValueError, reason):
                sheets.check(s)

    def test_only_the_exact_studies_of_a_sheet_may_use_its_openings(self):
        """A copy under another name, limit or purpose does not become an ordinary study."""
        plan, cell = sheets.formal(SHEET, CELLS[0], sheets.FULL), sheets.cell(SHEET, CELLS[0])
        self.assertEqual(sheets.claim(plan)[1:], (CELLS[0], sheets.FULL))
        self.assertIsNone(sheets.claim(cell))
        renamed = dict(name='mine', salt='mine')
        ordinary = {k: v for k, v in cell.items() if k != 'purpose'}
        for p in (dict(plan, **renamed), dict(plan, name='mine'), dict(plan, max_ece=.5), dict(plan, first_seed=1),
                  dict(plan, purpose=study.PILOT), dict(plan, first_seed=plan['first_seed']-5, **renamed),
                  dict(cell, **renamed), ordinary, dict(ordinary, **renamed)):
            with self.assertRaisesRegex(ValueError, 'is not one of its studies'):
                sheets.claim(p)
        committed = [json.loads(p.read_bytes()) for p in sorted(PLANS.glob('*.json'))]
        committed = [p for p in committed if p['schema'] == study.SCHEMA]
        self.assertGreater(len(committed), 5)
        self.assertEqual({sheets.claim(p) for p in committed}, {None})

    def test_preview_lists_every_game_without_an_engine(self):
        with TemporaryDirectory() as path, redirect_stdout(io.StringIO()) as text:
            tool.main(['preview', '--output', str(Path(path)/'all.json')])
            rows = json.loads((Path(path)/'all.json').read_text(encoding='utf8'))
        got = json.loads(text.getvalue())
        self.assertEqual(got['bounds'], dict(matrix_parents=256, matrix_forks=1152, formal_parents=832, formal_forks=3840))
        self.assertEqual([len(rows[n]) for n in (*CELLS, 'formal')], [64]*4+[832])
        self.assertEqual({r['opponent'] for r in rows['formal']}, {'pressure', 'range-pressure'})


def games(outcomes='win loss', arms=('win', 'loss'), probes=2, **changes):
    """64 finished games of one cell. outcomes and arms cycle over the openings."""
    out, outcomes = [], outcomes.split()
    for i, j in enumerate(sheets.jobs(sheets.cell(SHEET, CELLS[0]))):
        family, target = i//4, outcomes[(i//4) % len(outcomes)]
        probe = dict(status='comparable', refused={}, contrast=len(set(arms)) > 1)
        out.append(dict(position=i+1, state='played', split=j['split'], family=j['family'], opponent=j['opponent'],
                        natural=target != 'unresolved', sides=dict(subject=dict(target=target)), trajectory=f't{i}',
                        probes=[deepcopy(probe) for _ in range(0 if j['split'] == 'calibration' else probes)],
                        replayed=True, forks_replayed=True, **changes, number=family))
    return out


def judged(rows):
    return decision.verdict(rows, RULES, 2)


def pending(rows, keep):
    return [r if i < keep else dict({k: r[k] for k in ('position', 'split', 'family', 'opponent')}, state='pending')
            for i, r in enumerate(rows)]


class DecisionTests(unittest.TestCase):
    def test_a_complete_good_cell_passes_and_equal_results_are_counted_apart(self):
        v = judged(games())
        self.assertEqual((v['parents']['status'], v['q']['status'], v['q']['contrast_families']), ('pass', 'pass', 12))
        v = judged(games(arms=('win', 'win')))
        self.assertEqual((v['parents']['status'], v['q']['status'], v['q']['reasons'], v['q']['same_result']),
                         ('pass', 'fail', ['few-contrast-openings'], 96))

    def test_six_unresolved_games_of_sixty_four_pass_and_a_seventh_ends_the_cell(self):
        rows = games()
        for n, status in ((6, 'pass'), (7, 'fail')):
            for r in rows[:n]:
                r.update(natural=False, sides=dict(subject=dict(target='unresolved')))
            v = judged(rows)
            self.assertEqual((v['parents']['status'], v['parents']['unresolved'], v['planned']), (status, n, 64))
        # Nothing the other 57 games do can change that, so the cell may stop right there.
        early = judged(pending(rows, 7))
        self.assertEqual((early['parents']['reasons'], decision.finished(early)), (['unresolved-over-limit'], True))
        self.assertFalse(decision.finished(judged(pending(rows, 6))))

    def test_stopping_early_never_changes_a_verdict(self):
        """Whatever is called failed on a part must be failed on the whole, for every possible part."""
        good = games()
        bad = games('win unresolved')
        for r in bad[::3]:
            for p in r['probes']:
                p.update(status='undecided', contrast=False)
        for rows in (good, bad, games('win'), games(arms=('win', 'win'))):
            whole = judged(rows)
            for n in range(64):
                part = judged(pending(rows, n))
                for k in ('parents', 'q'):
                    self.assertNotEqual(part[k]['status'], 'pass')
                    if part[k]['status'] == 'fail':
                        self.assertEqual(whole[k]['status'], 'fail')

    def test_each_defect_has_its_own_reason(self):
        self.assertEqual(judged(games('win'))['parents']['reasons'], ['no-outcome-contrast'])
        rows = games()
        rows[9]['trajectory'] = rows[8]['trajectory']
        self.assertEqual((judged(rows)['parents']['reasons'], judged(rows)['parents']['repeated']),
                         (['repeated-games'], [[9, 10]]))
        rows = games()
        rows[0]['forks_replayed'] = False
        v = judged(rows)
        self.assertEqual((v['parents']['status'], v['unproved']), ('open', 1))
        rows = games()
        rows[5] = dict(pending(rows, 0)[5], state='failed')     # a failure keeps its place and decides nothing
        self.assertEqual((judged(rows)['parents']['status'], judged(rows)['failed']), ('open', 1))
        rows = games()
        kinds = ['no-alternative', 'refused', 'undecided', 'unverified', 'not-reached', 'same-boundary']
        for r, kind in zip(rows, kinds):
            r['probes'][0] = dict(status=kind, refused={'3': 'no-executed-difference'} if kind == 'refused' else {})
        q = judged(rows)['q']
        self.assertEqual([q[k] for k in ('no_alternative', 'refused', 'undecided', 'not_reached', 'same_boundary')], [1]*5)
        self.assertEqual((q['refused_because'], q['reasons']), ({'no-executed-difference': 1}, ['unverified-comparison']))
        rows = games()
        for r in rows[:10]:
            r['probes'][0] = dict(status='undecided', refused={})
        self.assertEqual(judged(rows)['q']['reasons'], ['undecided-over-limit'])       # 10 of 96

    def test_cells_are_judged_in_order_and_no_result_can_reorder_them(self):
        good, no_q = judged(games()), judged(games(arms=('win', 'win')))
        slow, part = judged(games('win unresolved')), judged(pending(games(), 3))

        def step(*found):
            got = decision.decide(SHEET, dict(zip(CELLS, (*found, *[None]*4)[:4])))
            return got['status'], got['next'] or got['cell'], got['mode']
        self.assertEqual(step(), ('collecting', CELLS[0], None))
        self.assertEqual(step(part), ('collecting', CELLS[0], None))
        self.assertEqual(step(good), ('selected', CELLS[0], 'full'))
        # Its time limit failed, so the other probes at that limit are not worth a game.
        self.assertEqual(step(slow), ('collecting', CELLS[2], None))
        self.assertEqual(step(slow, None, slow), ('stopped', None, None))
        self.assertEqual(step(no_q), ('collecting', CELLS[1], None))
        self.assertEqual(step(no_q, good), ('selected', CELLS[1], 'full'))
        self.assertEqual(step(no_q, no_q, no_q, no_q), ('selected', CELLS[0], 'parents'))
        self.assertEqual(step(slow, None, no_q, good), ('selected', CELLS[3], 'full'))
        for found, reason in (((good, good), 'after the decision'), ((slow, good), 'already failed'),
                              ((part, good), 'before this one was decided')):
            with self.assertRaisesRegex(ValueError, reason):
                step(*found)


def reports():
    """Everything the four heads need, as the real reports name it."""
    plan = sheets.formal(SHEET, CELLS[0], sheets.FULL)
    chosen = dict(status='selected', cell=CELLS[0], mode='full')
    rows = [dict(split=j['split'], family=j['family'], replayed=False, forks_replayed=True) for j in sheets.jobs(plan)]
    n = sheets.scale(plan)['parents']
    ready = dict(status='ready', blocked_by=[], not_advised=[], missing=[])
    return dict(plan=plan, registration=dict(study='s', cell=CELLS[0], mode='full', decision=chosen), decision=chosen,
                collected=dict(study='s', purpose=None, games=rows, repeats=dict(same_session=[])),
                joint=dict(study='s', sources='x', proof='p', fits={k: dict(reasons=[]) for k in admission.HEADS},
                           partitions={s: dict(referee=dict(verified=n[s])) for s in sheets.SPLITS}),
                support=dict(study='s', heads={k: deepcopy(ready) for k in admission.SEATS}), referee=[])


class AdmissionTests(unittest.TestCase):
    def held(self, change):
        r = reports()
        change(r)
        got = admission.judge(SHEET, **r)
        return {k: v['reasons'] for k, v in got['heads'].items() if not v['admitted']}

    def test_only_complete_evidence_admits_and_each_head_stands_alone(self):
        got = admission.judge(SHEET, **reports())
        self.assertEqual(got['admitted'], list(admission.HEADS))
        admission.allow(got, ['clone', 'value', 'q'])
        q = lambda r: r['joint']['fits']['q'].update(reasons=['no-comparable-start/dev'])     # noqa: E731
        self.assertEqual(self.held(q), dict(q=['no-comparable-start/dev']))
        self.assertEqual(self.held(lambda r: r.update(referee=['too-few-openings/train'])),
                         dict(referee=['too-few-openings/train']))
        r = reports()
        q(r)
        got = admission.judge(SHEET, **r)
        admission.allow(got, ['value'])
        for heads in (['q'], ['value', 'q']):       # a passing head carries no other
            with self.assertRaisesRegex(ValueError, 'fit held: q: no-comparable-start/dev'):
                admission.allow(got, heads)
        for heads in ([], ['referee'], ['q', 'q'], ['ppo']):
            with self.assertRaisesRegex(ValueError, 'name policy, value or Q heads'):
                admission.allow(got, heads)

    def test_forecast_proofs_repeats_and_the_diagnosis_all_hold(self):
        seats = set(admission.SEATS)

        def change(r):
            r['support']['heads']['value'].update(status='not-advised', not_advised=['no-outcome-contrast/train'])
        self.assertEqual(self.held(change), dict(value=['forecast-not-advised', 'no-outcome-contrast/train']))

        def missing(r):
            r['support']['heads']['q'].update(status='incomplete', missing=['dev'])
        self.assertEqual(self.held(missing), dict(q=['forecast-incomplete', 'not-recorded/dev']))

        def unproved(r):
            r['joint']['partitions']['dev']['referee'].update(verified=191)
            r['collected']['games'][448].update(forks_replayed=False)
        got = self.held(unproved)
        self.assertEqual((set(got), got['q']), (seats, ['unproved-forks/dev', 'unproved-parents/dev']))
        got = self.held(lambda r: [r['collected']['games'][0].pop(k) for k in ('replayed', 'forks_replayed')]
                        + [r['joint']['partitions']['train']['referee'].update(verified=447)])     # never played
        self.assertEqual((set(got), got['q']), (seats, ['unproved-forks/train', 'unproved-parents/train']))
        got = self.held(lambda r: r['collected']['repeats'].update(same_session=[[1, 2]]))
        self.assertEqual({k: v for k, v in got.items()}, dict.fromkeys(admission.HEADS, ['repeated-games']))
        for other in (dict(status='stopped', cell=None, mode=None), dict(status='selected', cell=CELLS[1], mode='full')):
            got = self.held(lambda r: r.update(decision=other))
            self.assertEqual(got, dict.fromkeys(admission.HEADS, ['no-supporting-diagnosis']))

    def test_a_diagnosis_or_foreign_report_is_refused_outright(self):
        for change, reason in (
                (lambda r: r['collected'].update(purpose=study.PILOT), 'a diagnostic study never fits'),
                (lambda r: r.update(plan=sheets.cell(SHEET, CELLS[0])), 'a diagnostic study never fits'),
                (lambda r: r['joint'].update(study='t'), 'reports of different studies')):
            with self.assertRaisesRegex(ValueError, reason):
                self.held(change)


def small(cells=2):
    """The same sheet at the size of a test. Its limits are minutes and its openings are its own."""
    s = deepcopy(SHEET)
    s['name'] = 'open-study-unit'
    c, sizes = s['common'], dict.fromkeys(s['formal']['families'], 2)
    c['settings'].update(economy_s=30)
    c['learner'].update(min_families=2, device='cpu', width=8)
    c['gate'].update(min_families=2, draws=100)
    c['known'] = ['pressure']
    s['matrix'].update(families=sizes, policy=dict(updates=1, families_per_update=2, replay_period=2, dev_per_update=1),
                       cells=[dict(s['matrix']['cells'][k], limit_s=t, probes=[15]) for k, t in ((0, 60), (2, 90))][:cells])
    s['formal'].update(families=sizes, policy=s['matrix']['policy'], sealed_families=2,
                       fork_proof_families=dict(train=1, dev=1))
    return s


@contextmanager
def world(end=18, status='win'):
    """Only the clock runs. Odd openings are decreed to seat 1 and even ones to seat 2, or none to anybody."""
    from sim.session import Session

    def step(self, orders=None, *, ticks=None):
        winners = (1+(self._world.seed+1) % 2,) if status == 'win' else ()
        return still_engine._step(end, status, winners)(self, orders, ticks=ticks)
    with patch.object(Session, 'step', step):
        yield


class World(unittest.TestCase):
    """A small sheet, a data root and the commands, on worlds that never move."""
    def setUp(self):
        if engines.kernel() in engines.UNDECLARED:
            self.skipTest('the sheet names AOE2_sim a4d23fc2')
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        (self.root/'sheets').mkdir()
        self.path = self.root/'sheets/open-study-unit.json'
        self.use(2)

        def isolated(engine, job, *, timeout, version):
            job = json.loads(encode(dict(job, version=version)))
            return json.loads(encode(tasks.engine_forms(job['games'], job['book']) if job['task'] == 'configs'
                                     else batches.replay_batch(job)))
        for p in (patch.object(sheets, 'FOLDER', self.root/'sheets'), patch.object(engines, 'checkout'), world(),
                  patch.object(replay, 'isolated', isolated), patch.object(replay, 'checkout'),
                  patch.object(replay, 'identities', lambda version: digest(pool.build_id()))):
            self.enterContext(p)
        self.shared = ['--engine', str(engines.package().parent), '--profile', str(siege_profile(self.root))]

    def use(self, cells):
        self.sheet = small(cells)
        self.path.write_text(json.dumps(self.sheet), encoding='utf8')
        self.cells = [c['name'] for c in self.sheet['matrix']['cells']]

    def call(self, stage, *args):
        engine = self.shared if stage in ('freeze', 'collect', 'replay', 'fit') else []
        with redirect_stdout(io.StringIO()) as text:
            self.code = tool.main([stage, '--sheet', str(self.path), '--data-root', str(self.root/'data'), *engine, *args])
        lines = text.getvalue()
        return json.loads(lines if stage in ('status', 'quality') else lines.splitlines()[-1])

    def finish(self, part):
        self.call('collect', '--part', part)
        return self.call('replay', '--part', part, '--branches')


@SIM
class CommandTests(World):
    """The commands from the first freeze to the last report."""
    def test_cells_are_collected_in_order_until_the_rules_select_one(self):
        first, second = self.cells
        with self.assertRaisesRegex(ValueError, 'freeze this part first'):
            self.call('collect', '--part', first)
        self.assertEqual(len(self.call('freeze')['cells']), 2)
        for args, reason in ((('collect', '--part', second), f'next: {first}'),
                             (('freeze', '--part', 'formal'), 'selected no formal study yet: collecting'),
                             (('quality',), 'selected no formal study yet')):
            with self.assertRaisesRegex(ValueError, reason):
                self.call(*args)
        part = self.call('collect', '--part', first, '--max-games', '3')
        self.assertEqual((part['started'], part['stopped'], part['splits']['train']['played']), (3, 'max-games', 3))
        self.assertEqual(self.call('status')['next'], first)
        done = self.call('collect', '--part', first)
        self.assertEqual((done['started'], done['verdict']['played'], done['verdict']['parents']['status']), (9, 12, 'open'))
        # Every order was refused here, so Q has no comparison and the next cell with other probes is tried.
        got = self.finish(first)['verdict']
        self.assertEqual((got['parents']['status'], got['q']['status']), ('pass', 'fail'))
        self.assertEqual(self.call('status')['next'], second)
        self.finish(second)
        chosen = self.call('status')
        self.assertEqual((chosen['status'], chosen['cell'], chosen['mode'], chosen['formal']),
                         ('selected', first, 'parents', None))

    def test_the_selected_formal_study_is_reported_and_admits_nothing(self):
        self.use(1)
        self.call('freeze')
        self.finish(self.cells[0])
        made = self.call('freeze', '--part', 'formal')
        self.assertEqual(self.call('freeze', '--part', 'formal'), made)
        home = Path(made['home'])
        self.assertFalse((home/'reference').exists())
        hidden = load(home/'open'/tool.SEALED)
        taken = {int(p.name.split('.')[0]) for p in (home.parent/'openings').iterdir()}
        self.assertTrue(taken.isdisjoint(hidden['seeds']) and len(hidden['seeds']) == 2)
        for split in sheets.SPLITS:
            self.call('collect', '--part', 'formal', '--split', split)
        self.assertEqual(self.call('collect', '--part', 'formal')['started'], 0)
        alone = self.call('quality')
        self.assertEqual((self.code, alone['admission']['admitted']), (3, []))
        self.assertIn('unproved-parents/train', alone['admission']['heads']['value']['reasons'])
        self.assertIn('no-collection-proof', alone['admission']['heads']['referee']['reasons'])
        out = self.root/'g'
        collection.collect(home, out, engine=self.root/'engine', cache=self.root/'cache', sealed_schedule=hidden)
        whole = self.call('quality', '--collection', str(out))
        heads = {k: v['reasons'] for k, v in whole['admission']['heads'].items()}
        self.assertEqual(whole['partitions']['train']['referee'], dict(verified=4, families=2, decided=4, draw=0, unresolved=0))
        self.assertFalse([r for v in heads.values() for r in v if r.startswith('unproved-parents')])
        self.assertIn('no-intervention-opportunities/train', heads['q'])
        self.assertIn('too-few-openings/train', heads['referee'])
        self.assertNotIn('pilot-plan-never-fits', heads['referee'])
        self.assertFalse(any((home/n).exists() for n in tool.pilot.LATER))
        with self.assertRaisesRegex(ValueError, 'fit held: q: .*no-intervention-opportunities/train'):
            self.call('fit', '--heads', 'q', '--collection', str(out))
        self.check_fit(home, out)
        self.check_damage(home)

    def check_fit(self, home, out):
        """Only asked and admitted heads reach the loader. The fit itself is replaced."""
        judge = admission.judge

        def admitted(*args, **kwargs):
            got = judge(*args, **kwargs)
            got['heads']['value'] = dict(admitted=True, reasons=[])
            return got
        with patch.object(admission, 'judge', admitted), \
                patch.object(tool.Experiment, 'fit_heads', autospec=True, return_value={}) as started:
            with self.assertRaisesRegex(ValueError, 'fit held: q'):
                self.call('fit', '--heads', 'value', 'q', '--collection', str(out))
            started.assert_not_called()
            self.call('fit', '--heads', 'value', '--collection', str(out))
        started.assert_called_once()
        self.assertEqual(started.call_args.args[1:], ())        # the study alone, and nothing the referee said
        self.assertEqual(started.call_args.kwargs, dict(tasks=('value',), parallel=1))
        self.assertEqual(len(list((home/'open').glob('admission-*'))), 1)

    def check_damage(self, home):
        """A lost game, and a registration for another cell, stop the formal study at once."""
        folder = next((home/'reference/dev/games').iterdir())
        kept = self.root/'kept'
        shutil.move(folder, kept)
        got = self.call('quality')['admission']['heads']
        self.assertTrue(all(f'reference/missing-games/dev' in got[k]['reasons'] for k in admission.SEATS))
        shutil.move(kept, folder)
        path = home/'open/registration.json.gz'
        record = archive.read(path)
        path.unlink()
        archive.write(path, dict(record, mode='full'))
        for args in (('quality',), ('collect', '--part', 'formal')):
            with self.assertRaisesRegex(ValueError, 'describes another study'):
                self.call(*args)

    def test_a_cell_stops_by_rule_and_never_fits(self):
        first = self.cells[0]
        self.call('freeze', '--part', first)
        with world(60, 'timeout'):      # every game now runs into its time limit
            done = self.call('collect', '--part', first)
        self.assertEqual((done['started'], done['stopped'], done['verdict']['parents']['reasons']),
                         (2, 'cell-decided', ['unresolved-over-limit']))
        self.assertEqual((done['verdict']['planned'], self.call('status')['next']), (12, self.cells[1]))
        with self.assertRaisesRegex(ValueError, 'do not allow this cell now'):
            self.call('collect', '--part', first)
        run, _ = tool._run(self.sheet, Namespace(part=first, engine=self.shared[1], profile=self.shared[3]),
                           tool._base(self.root/'data'))
        for call in (run.fit_heads, run.cycle, run.qualify):
            with self.assertRaisesRegex(ValueError, 'cannot fit, qualify or test'):
                call()
        (run.home/'heads').mkdir()
        with self.assertRaisesRegex(ValueError, 'a later stage touched'):
            self.call('status')


class CacheTests(unittest.TestCase):
    def test_a_judgement_is_read_again_after_any_change(self):
        with TemporaryDirectory() as path:
            root, calls = Path(path), []
            (root/'a').write_text('1')

            def ask():
                return gate.once('unit', [root, root/'absent'], lambda: calls.append(1) or len(calls))
            self.assertEqual((ask(), ask()), (1, 1))
            for n, change in enumerate((lambda: (root/'heads').mkdir(), lambda: (root/'heads/b').write_text('x'),
                                        lambda: (root/'a').write_text('22'), lambda: (root/'a').unlink()), 2):
                change()
                self.assertEqual((ask(), ask()), (n, n))

            def fails():
                raise ValueError('no')
            for _ in range(2):      # a refusal is never remembered as a yes
                with self.assertRaisesRegex(ValueError, 'no'):
                    gate.once('refused', [root], fails)

    def test_gate_once_detects_same_size_preserved_mtime_concurrent_edit_and_aliasing(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            target = root/'a'
            target.write_bytes(b'1111')
            calls = []

            def read_val():
                calls.append(1)
                return dict(val=target.read_text())

            first = gate.once('unit-atomic', [root], read_val)
            self.assertEqual((first, len(calls)), (dict(val='1111'), 1))
            # Mutating returned dict never aliases into gate._KEPT.
            first['val'] = 'mutated'
            self.assertEqual(gate.once('unit-atomic', [root], read_val), dict(val='1111'))
            self.assertEqual(len(calls), 1)
            # Same-size overwrite with preserved mtime_ns MUST invalidate immediately.
            st = target.stat()
            target.write_bytes(b'2222')
            os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns))
            self.assertEqual((target.stat().st_size, target.stat().st_mtime_ns), (st.st_size, st.st_mtime_ns))
            self.assertEqual(gate.once('unit-atomic', [root], read_val), dict(val='2222'))
            self.assertEqual(len(calls), 2)
            # Concurrent edit during work() MUST retry instead of caching under stale digest.
            swapped = [False]

            def work_with_swap():
                calls.append(1)
                val = target.read_text()
                if not swapped[0]:
                    swapped[0] = True
                    target.write_bytes(b'3333')
                return dict(val=val)

            got = gate.once('unit-swap', [root], work_with_swap)
            self.assertEqual(got, dict(val='3333'))
            self.assertEqual(len(calls), 4)
            # Restoring 2222 sees 2222, never stale 3333.
            target.write_bytes(b'2222')
            self.assertEqual(gate.once('unit-swap', [root], read_val), dict(val='2222'))


class BudgetTests(unittest.TestCase):
    def test_a_budget_ends_before_the_next_game(self):
        b = tool.Budget(games=2)
        self.assertEqual([b(), b(), b(), b.started, b.why], [False, False, True, 2, 'max-games'])
        with patch.object(tool.time, 'monotonic', side_effect=[0, 59, 60]):
            b = tool.Budget(minutes=1)
            self.assertEqual([b(), b(), b.why], [False, True, 'max-minutes'])
        for bad in (dict(games=0), dict(minutes=0)):
            with self.assertRaisesRegex(ValueError, 'invalid'):
                tool.Budget(**bad)

    def test_only_a_committed_sheet_is_used(self):
        with TemporaryDirectory() as path:
            copy = Path(path)/'open-study-v1.json'
            shutil.copy(sheets.DEFAULT, copy)
            with self.assertRaisesRegex(ValueError, 'only a committed sheet'):
                tool.main(['quality', '--sheet', str(copy), '--data-root', path])


if __name__ == '__main__':
    unittest.main()

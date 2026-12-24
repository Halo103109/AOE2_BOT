"""Policy diagnosis on synthetic archives. No simulator, torch, fit or recorded game."""
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
from importlib.util import find_spec, module_from_spec, spec_from_file_location
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training.loop import archive, evaluation, games, guards, policy_baseline, shards
from training.loop.actions import ACTIONS, COMBINED, extra_names
from training.loop.observation import FIELDS
from training.loop.predict import STATE
from training.loop.protocol import digest
from training.loop.representation import CHANNELS, GRID, SCHEMA_ID, TABLES

ROOT = Path(__file__).resolve().parents[1]
# AOE2_sim also ships a package named tools. With it on the path, an ordinary
# import would find that package, so load this file directly.
_SPEC = spec_from_file_location('loop_policy_diagnosis', ROOT/'tools'/'loop_policy_diagnosis.py')
tool = module_from_spec(_SPEC)
_SPEC.loader.exec_module(tool)

FOES = ['screen-foe', 'bow-foe']
EXTRAS = dict(combined=True)
LABELS = ACTIONS+extra_names(EXTRAS)
BOWS, SCREENS, SCOUTS, BOTH = 6, 7, 8, LABELS.index((COMBINED, 'base'))
COLUMNS = TABLES['options'].columns
VALUES = {0: {}, BOWS: dict(bows=.2, authorize_bows=1.), SCREENS: dict(screens=.2, authorize_screens=1.),
          SCOUTS: dict(horses=.2, authorize_scouts=1.), BOTH: dict(screens=.2, horses=.2)}
PLAN = dict(name='synthetic', salt='policy-diagnosis-test', teach='rule', known=FOES, unseen=['hidden-foe'],
            cases=[dict(name='lines', lineup=['@', '?'], game=dict(teams=[1, 2], hz=2, limit_s=600))],
            settings=dict(period=15, economy_s=60, probes=[], alternatives=5, screen_probe=True, extras=EXTRAS),
            learner=dict(width=8, batch=4, device='cuda', tasks=dict(clone=dict(epochs=2), value={})),
            gate=dict(draws=200))
FROZEN = dict(plan=PLAN, openings=games.allocate(100, dict(train=2, dev=2, test=1), PLAN['salt']),
              pool=digest('pool'), engine=digest('engine'), reference=digest('reference'),
              entries=dict(rule={}), rules=None, book=None)


def step(teacher, legal, *, screens=0, waiting=False, base=None):
    """One decision. waiting: production lines are busy, so nothing can be sent now."""
    return dict(teacher=teacher, legal=legal, screens=screens, waiting=waiting, base=base or {})


FORCED = step(0, [0])
OPENING = step(BOWS, [0, BOWS])
WAITING = step(BOTH, [0, BOWS, SCREENS, BOTH], screens=4, waiting=True)
CONTACT = step(BOTH, [0, BOWS, SCREENS, BOTH], screens=4)
USUAL = [FORCED, OPENING, WAITING, CONTACT]


def state(s, labels=LABELS):
    def option(k):
        values = dict(VALUES[k], **s['base']) if k == 0 else dict(VALUES[k])
        if s['waiting'] and k:
            values = {c: v for c, v in values.items() if c.startswith('authorize')}
            values['waiting_for_site'] = 1.
        return [[values.get(c, 0.) for c in COLUMNS], [*labels[k], '', '', '', '']]
    tables = {k: [[[0.]*len(t.columns), ['']*len(t.tags)]] if k in ('context', 'history') else []
              for k, t in TABLES.items()}
    return dict(schema=SCHEMA_ID, choices=list(s['legal']), map=[[0.]*GRID**2 for _ in CHANNELS],
                tables=dict(tables, options=[option(k) for k in s['legal']]))


def played(pool, job, script, labels=LABELS):
    """Everything archive.play returns, without a game."""
    match, stop = digest(['match', job]), 30*len(script)+30
    ids = dict(seat=job['seat'], seed=job['seed'], family=job['family'], split=job['split'], match=match,
               source='sim', target='win', teacher=digest('rule'))
    rows = []
    for i, s in enumerate(script):
        x = [0.]*(STATE-1)+[1.]
        x[FIELDS.index('visible_screens')-len(FIELDS)] = s['screens']/20
        rows.append(dict(ids, tick=30*i, id=digest([match, i]), x=x, state=state(s, labels),
                         mask=[k in s['legal'] for k in range(len(LABELS))], expert=s['teacher']))
    audit = dict(ids, ending='conquest', count=len(rows), continuation=digest('c'), stop=stop, receipt=digest('r'),
                 controller=digest('rule'))
    evidence = dict(match=match)
    return dict(inputs=dict(clone=[(rows, audit)]), evidence=evidence, summary=dict(
        job=job, pool=pool.identity, engine=pool.engine, source='sim', match=match, hash=digest(['h', match]),
        seconds=stop/2, status='win', winners=[job['seat']], ending='conquest', probes=[], evidence=digest(evidence),
        subject=dict(target='win', decisions=len(rows)), opponent=dict(target='loss')))


class Scorer:
    """A hand-written policy: a function from one row to an action."""
    def __init__(self, choose):
        self.choose, self.rows = choose, 0

    def many(self, batch):
        self.rows += len(batch)
        return [dict(pi=[float(k == self.choose(r)) for k in range(len(r['mask']))]) for r in batch]


def usual(job):
    return USUAL


class DiagnosisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Build the usual games once. Each test edits its own copy.
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.usual = Path(tmp.name)
        for split in ('train', 'dev'):
            cls.build(cls.usual/split, split, usual)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)/'private-place'/'study'
        archive.write(self.home/'protocol.json.gz', FROZEN)

    def sample(self, split, script=usual, labels=LABELS):
        root = self.home/'reference'/split
        if script is usual and labels is LABELS:
            shutil.copytree(self.usual/split, root)
            return shards.open_index(root/'datasets'/'clone')
        return self.build(root, split, script, labels)

    @staticmethod
    def build(root, split, script, labels=LABELS):
        """The real collection and shard writers around hand-written trajectories."""
        pool = SimpleNamespace(identity=FROZEN['pool'], engine=FROZEN['engine'], entries=FROZEN['entries'], hosts={})
        jobs = games.schedule(PLAN['cases'], FROZEN['openings'][split], ['rule'], FOES, salt=PLAN['salt'],
                              split=split, stage='reference')
        with patch.object(archive, 'play', lambda pool, job, **_: played(pool, job, script(job), labels)):
            results = archive.collect(root, pool, jobs, **tool._settings(FROZEN))
        return shards.build(root, 'clone', results, reference=FROZEN['reference'], engine=FROZEN['engine'],
                            split=split, salt=PLAN['salt'])

    def fill(self, train=usual, dev=usual):
        return self.sample('train', train), self.sample('dev', dev)

    def completed_clone_fixture(self, train, name):
        """Real checkpoint shape, public synthetic records, NO optimizer step.

        The fixture uses the actual train admission and protocol plus a real
        deterministic CPU model. Moments/counters emulate the completed
        checkpoint only to test persistence, not to claim model performance.
        """
        import torch
        from training.loop import learner
        from training.loop.experiment import Experiment
        from training.loop.rich import Structured, vocabulary
        cfg = deepcopy(PLAN)
        cfg['learner'].update(device='cpu', architecture='structured', seed=7)
        cfg['learner']['tasks']['clone']['epochs'] = 1
        study = SimpleNamespace(config=cfg, id=digest(name), reference=FROZEN['reference'],
                                engine=FROZEN['engine'], limits=SimpleNamespace(draws=100),
                                population=lambda split: dict(split=split), seeds=FROZEN['openings'])
        ex = Experiment(study, self.home)
        ex.home = self.home
        settings = ex._settings('clone')
        counts = learner.prepare(train, settings)
        net = Structured(settings.width, vocabulary(train['rows']), seed=settings.seed)
        with torch.no_grad():
            net.actor.baseline.weight[-1].zero_()
            net.actor.baseline.bias[-1].zero_()
        model = net.export(train['reference'], phases=['clone'])
        updates = -(-len(train['rows'])//settings.batch)
        moments = [dict(step=float(updates), exp_avg=torch.zeros_like(p).tolist(),
                        exp_avg_sq=torch.zeros_like(p).tolist()) for p in learner._parts(net, 'clone')]
        final = dict(plan=learner.protocol(train, settings, None), counts=counts,
                     epoch=1, updates=updates, curve=[dict(epoch=1, updates=updates, loss=0.,
                                                         grad_norm_max=0., decision_kl=None)],
                     model=model, optimizer=moments, finished=True, kl_stop=False)
        def completed(root, ds):
            self.assertEqual(shards.dataset_id(ds), final['plan']['data'])
            archive.write(root/'epoch-000001.json.gz', final)
            archive.write(root/'final.json.gz', final)
            return final
        return ex, model, final, completed

    def heads(self, train, dev, accuracy, **changes):
        spec = dict(schema='ab.loop.structured.v2', reference=FROZEN['reference'], phases=['clone'], width=8)
        spec.update(changes.pop('spec', {}))
        report = dict(model=digest(spec), dataset=shards.dataset_id(dev), nontrivial_accuracy=accuracy)
        origin = dict(data=shards.dataset_id(train), phase='clone', initial=None,
                      settings=dict(width=8, batch=4, device='cuda', epochs=2, lr=.1))
        files = dict(model=spec, final=dict(model=spec, finished=True, plan=dict(origin, **changes.pop('plan', {}))),
                     assessment=report, gate=dict(model=digest(spec), assessment=digest(report),
                                                  hold=['most-choices-missed/override']))
        for name, value in files.items():
            path = self.home/'heads'/'clone'/(name+'.json.gz')
            path.unlink(missing_ok=True)
            archive.write(path, dict(value, **changes.get(name, {})))

    def run_model(self, choose):
        scorer = Scorer(choose)
        with patch.object(tool, 'open_scorer', lambda spec, device: scorer):
            return tool.diagnose(self.home, model=True), scorer

    def refuse(self, message, **kwargs):
        with self.assertRaisesRegex(tool.Evidence, message):
            tool.diagnose(self.home, **kwargs)

    def test_strata_and_teacher_intents(self):
        self.fill()
        out = tool.diagnose(self.home)
        self.assertEqual((out['mode'], out['model'], set(out['data'])), ('data', None, {'train', 'dev'}))
        train = out['data']['train']
        self.assertEqual((train['decisions'], train['games'], train['openings'], train['forced']), (32, 8, 2, 8))
        sizes = {k: v['all']['decisions'] for k, v in train['strata'].items()}
        self.assertEqual(sizes, dict(controllable=24, switch=16, switch_now=8, first_switch=8, first_switch_now=8))
        every = train['strata']['controllable']['all']
        self.assertEqual(every['legal_actions'], {2: 8, 4: 16})
        self.assertEqual(every['teacher'], {
            'screens+scouts': dict(decisions=16, openings=2, share=.666667),
            'bows': dict(decisions=8, openings=2, share=.333333)})
        for name in FOES:
            self.assertEqual(train['strata']['first_switch'][name]['games'], 4)

    def test_opponent_comes_from_the_job_and_empty_groups_stay_visible(self):
        self.fill(dev=lambda j: USUAL if j['opponent'] == FOES[0] else [OPENING])
        out = tool.diagnose(self.home)
        strata = out['data']['dev']['strata']
        self.assertEqual(strata['switch'][FOES[0]]['decisions'], 8)
        self.assertEqual(strata['switch'][FOES[1]], dict(decisions=0, games=0, openings=0))
        self.assertEqual(out['dev']['switch'][FOES[1]], dict(decisions=0, openings=0))

    def reindex(self, split, results):
        root = self.home/'reference'/split
        path, index = root/'results.json.gz', root/'datasets'/'clone'/'index.json.gz'
        manifest = archive.read(index)
        path.unlink()
        index.unlink()
        archive.write(path, results)
        manifest['results'] = digest(results)
        archive.write(index, manifest)

    def test_resealed_match_swap_cannot_reverse_opponents_or_change_pooled_diagnosis(self):
        menu = [0, BOWS, SCREENS]
        train, dev = self.fill(train=lambda j: [step(SCREENS, menu)],
                               dev=lambda j: [step(SCREENS if j['opponent'] == FOES[0] else BOWS, menu)])
        self.heads(train, dev, .5)
        before, _ = self.run_model(lambda r: SCREENS)
        self.assertEqual(before['attribution']['train']['mapped'], 8)
        self.assertEqual(before['attribution']['dev']['mapped'], 8)
        self.assertEqual([before['dev']['controllable'][foe]['hits']['menu']['action']
                          for foe in FOES], [1., 0.])
        root = self.home/'reference'/'dev'
        changed = archive.read(root/'results.json.gz')
        # Only the aggregate match labels are exchanged between scheduled jobs.
        # Same family, side, outcome and number of decisions pass the old gate.
        for a in [x for x in changed if x['job']['opponent'] == FOES[0]]:
            job = a['job']
            b, = [x for x in changed if x['job']['opponent'] == FOES[1] and all(
                x['job'][k] == job[k] for k in ('seed', 'family', 'reverse', 'seat', 'case'))]
            a['match'], b['match'] = b['match'], a['match']
        self.reindex('dev', changed)
        self.refuse('^clone model: ', model=True)  # Do not weaken the model/data lineage guard.
        # Recreate only the hand-written fixture's receipt for the new index.
        # The exact shard rows, stand-in scorer and teacher actions stay put.
        dev = shards.open_index(root/'datasets'/'clone')
        self.heads(train, dev, .5)
        seen = []
        def many(batch):
            for r in batch:
                self.assertTrue({'opponent', 'job', 'case', 'mapping', 'attribution'}.isdisjoint(r))
                seen.append(digest([r['x'], r['mask'], r['state']]))
            return [dict(pi=[float(k == SCREENS) for k in range(len(r['mask']))]) for r in batch]
        with patch.object(tool, 'open_scorer', return_value=SimpleNamespace(many=many)):
            actual = tool.diagnose(self.home, model=True)
        self.assertEqual(seen, [digest([r['x'], r['mask'], r['state']]) for r in dev['rows']])
        self.assertEqual(actual['attribution']['dev'],
                         dict(trajectories=8, mapped=0, unmapped={'conflicting-summary': 8},
                              invalid_records={}, unknown_decisions=8, evidence='verified-archive'))
        self.assertEqual(actual['attribution']['train'], before['attribution']['train'])
        for foe in FOES:
            self.assertEqual(actual['dev']['controllable'][foe], dict(decisions=0, openings=0))
        self.assertEqual(actual['prior'], before['prior'])
        self.assertEqual(actual['menu_prior'], before['menu_prior'])
        self.assertEqual(actual['model'], before['model'])
        for stratum in tool.STRATA:
            self.assertEqual(actual['dev'][stratum]['all'], before['dev'][stratum]['all'])
            self.assertEqual(actual['data']['dev']['strata'][stratum]['all'],
                             before['data']['dev']['strata'][stratum]['all'])

    def test_unreadable_or_invalid_receipts_make_only_attribution_unknown(self):
        self.fill()
        baseline = tool.diagnose(self.home)
        for split in tool.SPLITS:
            root = self.home/'reference'/split
            result = archive.read(root/'results.json.gz')[0]
            folder = root/'games'/result['artifact']
            for kind, problem, replacement in (
                    ('summary', 'conflicting-summary', None),
                    ('summary', 'conflicting-summary', {'match': []}),
                    ('recording', 'missing-recording', 'missing'),
                    ('recording', 'conflicting-recording', 'deflate')):
                with self.subTest(split=split, kind=kind, problem=problem):
                    path = folder/(kind+'.json.gz')
                    original = path.read_bytes()
                    path.unlink()
                    try:
                        if replacement == 'deflate':
                            path.write_bytes(b'\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff'+b'\x07'+b'\x00'*20)
                        elif replacement != 'missing':
                            archive.write(path, replacement)
                        after = tool.diagnose(self.home)
                        self.assertEqual(after['attribution'][split]['mapped'], 7)
                        self.assertEqual(after['attribution'][split]['unmapped'], {problem: 1})
                        self.assertEqual(after['attribution'][split]['unknown_decisions'], len(USUAL))
                        self.assertEqual(after['prior'], baseline['prior'])
                        self.assertEqual(after['menu_prior'], baseline['menu_prior'])
                        for name in tool.STRATA:
                            self.assertEqual(after['dev'][name]['all'], baseline['dev'][name]['all'])
                    finally:
                        path.write_bytes(original)

    def test_malformed_aggregate_does_not_weaken_existing_admission(self):
        self.fill()
        path = self.home/'reference'/'dev'/'results.json.gz'
        original = archive.read(path)
        for malformed in (None, {'match': []}, deepcopy(original[0])):
            with self.subTest(malformed=type(malformed).__name__):
                self.reindex('dev', original+[malformed])
                self.refuse('^dev results: ')

    def test_value_and_clone_archive_partition_boundaries(self):
        self.fill()
        ds, proof = tool.load(self.home, FROZEN, 'train')
        self.assertEqual(len(proof.where), 8)
        pool = SimpleNamespace(identity=FROZEN['pool'], engine=FROZEN['engine'], entries=FROZEN['entries'])
        jobs = list(games.schedule(PLAN['cases'], FROZEN['openings']['train'], ['rule'], FOES,
                                   salt=PLAN['salt'], split='train', stage='reference'))
        root = self.home/'reference'/'train'
        wrong = tool.value_strata.verify_archive(ds, root, pool=pool, jobs=jobs,
                                                expected_settings=dict(tool._settings(FROZEN), period=100))
        self.assertEqual(wrong.reasons, {'invalid-schedule': 8})
        # Rejected before any archive read. No actual sealed data is created.
        with patch.object(archive, 'read', side_effect=AssertionError('partition opened')):
            with self.assertRaisesRegex(ValueError, 'clone train/dev'):
                tool.value_strata.verify_archive(dict(ds, split='test'), root, pool=pool, jobs=jobs)
            with self.assertRaisesRegex(ValueError, 'value dev/test'):
                tool.value_strata.verify_archive(dict(ds, task='value'), root, pool=pool, jobs=jobs)

    def test_receipt_symlink_is_unknown_and_never_opens_another_partition(self):
        self.fill()
        root = self.home/'reference'/'dev'
        result = archive.read(root/'results.json.gz')[0]
        original = root/'games'/result['artifact']/'recording.json.gz'
        outside = self.home/'reference'/'test'/'recording.json.gz'
        outside.parent.mkdir(parents=True)
        original.rename(outside)
        try:
            original.symlink_to(outside)
        except OSError as exc:
            self.skipTest(f'cannot create fixture symlink: {type(exc).__name__}')
        opened, read = [], archive.read
        def spy(path, *args):
            opened.append(Path(path).resolve())
            return read(path, *args)
        with patch.object(archive, 'read', spy):
            after = tool.diagnose(self.home)
        self.assertEqual(after['attribution']['dev']['unmapped'], {'conflicting-recording': 1})
        self.assertTrue(opened and all(not p.is_relative_to(outside.parent.resolve()) for p in opened))

    def test_primary_archive_cannot_follow_a_link_into_test_or_another_head(self):
        _, dev = self.fill()
        root = self.home/'reference'/'dev'
        checks = ((root/'schedule.json.gz', 'schedule', self.home/'reference'/'test'/'schedule.json.gz'),
                  (root/'results.json.gz', 'results', self.home/'reference'/'test'/'results.json.gz'),
                  (dev.root/'index.json.gz', 'clone data', root/'datasets'/'value'/'index.json.gz'),
                  (dev.root/(dev.index['chunks'][0]['key']+'.json.gz'), 'clone data',
                   self.home/'reference'/'test'/'part.json.gz'))
        for path, stage, outside in checks:
            with self.subTest(stage=stage):
                outside.parent.mkdir(parents=True, exist_ok=True)
                path.rename(outside)
                try:
                    path.symlink_to(outside)
                except OSError as exc:
                    outside.rename(path)
                    self.skipTest(f'cannot create fixture symlink: {type(exc).__name__}')
                opened, read = [], archive.read
                def spy(p, *args):
                    opened.append(Path(p).resolve())
                    return read(p, *args)
                try:
                    with patch.object(archive, 'read', spy):
                        self.refuse('^dev '+stage+': ')
                    self.assertNotIn(outside.resolve(), opened)
                finally:
                    path.unlink()
                    outside.rename(path)

    def test_delegation_shows_what_the_base_would_build(self):
        same = step(0, [0, BOWS], screens=4, base=dict(screens=.2))
        self.fill(dev=lambda j: [same, step(0, [0, BOWS])])
        group = tool.diagnose(self.home)['data']['dev']['strata']['controllable']['all']
        self.assertEqual(group['delegated_orders'], {'screens': 8, 'none': 8})
        self.assertEqual(set(group['teacher']), {'delegate'})

    def test_prior_is_learned_on_train_alone(self):
        # Development always wants screens. Training never chose them.
        self.fill(dev=lambda j: [step(SCREENS, [0, BOWS, SCREENS, BOTH]), step(0, [0, SCREENS])])
        out = tool.diagnose(self.home)
        self.assertEqual([r['action'] for r in out['prior']['ranking']], [BOTH, BOWS, 0, SCREENS])
        self.assertEqual(out['prior']['ranking'][0], dict(action=BOTH, share=2/3, chosen=16, offered=16,
                                                          label=COMBINED+'/base', line='screens+scouts'))
        hits = out['dev']['controllable']['all']['hits']
        # 0 and 7 tie at zero in training, so the lower number is the guess.
        self.assertEqual((hits['prior']['action'], hits['delegate']['action']), (.5, .5))
        self.assertEqual(hits['prior']['by_teacher_line']['screens'],
                         dict(decisions=8, openings=2, action=0., line=0., predicted={'screens+scouts': 8}))

    def test_equal_shares_go_to_the_lower_action(self):
        for script in ([step(SCREENS, [0, BOWS, SCREENS]), step(BOWS, [0, BOWS, SCREENS])],
                       [step(BOWS, [0, BOWS, SCREENS]), step(SCREENS, [0, BOWS, SCREENS])]):
            rows = [dict(family=f, match=f, controllable=True, teacher=s['teacher'], legal=tuple(s['legal']))
                    for f in 'abcdefg' for s in script]
            for part in (rows, rows[::-1]):
                order, _ = tool.learn_prior(part)
                self.assertEqual(order, [BOWS, SCREENS, 0])
        # One long opening does not outvote two short ones.
        rows = [dict(family=f, match=f, controllable=True, teacher=k, legal=(0, BOWS, SCREENS))
                for f, k, n in (('a', BOWS, 9), ('b', SCREENS, 1), ('c', SCREENS, 1)) for _ in range(n)]
        self.assertEqual(tool.learn_prior(rows)[0], [SCREENS, BOWS, 0])
        self.assertEqual(tool.guess([BOWS, 0], (0, BOWS)), BOWS)
        self.assertEqual(tool.guess([BOWS], (SCREENS, SCOUTS)), SCREENS)

    def test_openings_weigh_the_same_whatever_their_length(self):
        long = FROZEN['openings']['dev'][0]
        self.fill(dev=lambda j: [OPENING]*9 if j['seed'] == long else [step(0, [0, BOWS])])
        group = tool.diagnose(self.home)['dev']['controllable']['all']
        self.assertEqual((group['decisions'], group['openings']), (40, 2))
        self.assertEqual((group['hits']['prior']['action'], group['hits']['delegate']['action']), (.5, .5))
        pair = group['paired']['prior-delegate']
        self.assertEqual(sorted(pair['by_opening'].values()), [-1., 1.])
        self.assertEqual((pair['delta'], pair['low'], pair['high'], pair['better'], pair['worse']),
                         (0., -1., 1., 1, 1))

    def test_model_is_compared_on_the_same_rows(self):
        odd = step(SCREENS, [0, BOWS, SCREENS, BOTH], screens=4)
        train, dev = self.fill(dev=lambda j: [FORCED, OPENING, CONTACT, odd])
        self.heads(train, dev, 1.)
        teacher = {(r['match'], r['tick']): r['expert'] for r in dev['rows']}
        out, scorer = self.run_model(lambda r: teacher[r['match'], r['tick']])
        self.assertEqual(scorer.rows, 32)     # development only, never the training rows
        self.assertEqual(out['model']['nontrivial_accuracy'], dict(published=1., here=1., equal=True))
        self.assertEqual(out['model']['imitation_gate_hold'], ['most-choices-missed/override'])
        first = out['data']['dev']['strata']['first_switch']['all']
        self.assertEqual((first['decisions'], set(first['teacher'])), (8, {'screens+scouts'}))
        group = out['dev']['switch']['all']
        self.assertEqual([group['hits'][k]['action'] for k in ('prior', 'delegate', 'model')], [.5, 0., 1.])
        self.assertEqual(group['paired']['model-prior']['delta'], .5)
        self.assertEqual(group['beyond_prior'],
                         dict(same_as_prior=.5, prior_missed=8, openings=2, model_hits_there=1.))

    def test_a_frequency_copy_shows_no_gain(self):
        odd = step(SCREENS, [0, BOWS, SCREENS, BOTH], screens=4)
        train, dev = self.fill(dev=lambda j: [OPENING, CONTACT, odd])
        self.heads(train, dev, .9)
        out, _ = self.run_model(lambda r: BOTH if r['mask'][BOTH] else BOWS)
        group = out['dev']['controllable']['all']
        self.assertEqual(group['beyond_prior'],
                         dict(same_as_prior=1., prior_missed=8, openings=2, model_hits_there=0.))
        self.assertEqual({k: group['paired']['model-prior'][k] for k in ('delta', 'low', 'high')},
                         dict(delta=0., low=0., high=0.))
        self.assertFalse(out['model']['nontrivial_accuracy']['equal'])

    def test_a_menu_reader_cannot_pass_for_a_situation_reader(self):
        # Two legal sets, two teacher actions, and the same visible army in both.
        def script(job):
            return [step(BOWS, [0, BOWS, SCREENS], screens=4), step(SCREENS, [0, BOWS, SCREENS, BOTH], screens=4)]
        train, dev = self.fill(script, script)
        self.heads(train, dev, 1.)
        out, _ = self.run_model(lambda r: SCREENS if r['mask'][BOTH] else BOWS)
        group = out['dev']['controllable']['all']
        self.assertEqual({k: v['action'] for k, v in group['hits'].items()},
                         dict(delegate=0., prior=.5, menu=1., model=1.))
        self.assertEqual({k: v['delta'] for k, v in group['paired'].items()},
                         {'prior-delegate': .5, 'menu-prior': .5, 'menu-delegate': 1.,
                          'model-menu': 0., 'model-prior': .5, 'model-delegate': 1.})
        self.assertEqual(set(group['paired']['model-menu']['by_opening'].values()), {0.})
        self.assertEqual(group['beyond_menu'],
                         dict(same_as_menu=1., menu_missed=0, openings=0, model_hits_there=None))
        self.assertEqual([(m['menu'], m['action'], m['share'], m['decisions'], m['openings'])
                          for m in out['menu_prior']['menus']],
                         [([0, BOWS, SCREENS], BOWS, 1., 8, 2), ([0, BOWS, SCREENS, BOTH], SCREENS, 1., 8, 2)])
        self.assertEqual((out['measures']['paid_production'], out['measures']['terminal_return']), (None, None))

    def test_reading_the_battle_beats_the_menu(self):
        def script(job):
            return [step(BOWS, [0, BOWS, SCREENS]), step(SCREENS, [0, BOWS, SCREENS], screens=4)]
        train, dev = self.fill(script, script)
        self.heads(train, dev, 1.)
        column = FIELDS.index('visible_screens')-len(FIELDS)
        group = self.run_model(lambda r: SCREENS if r['x'][column] else BOWS)[0]['dev']['controllable']['all']
        self.assertEqual((group['hits']['menu']['action'], group['paired']['model-menu']['delta']), (.5, .5))
        self.assertEqual(group['beyond_menu'],
                         dict(same_as_menu=.5, menu_missed=8, openings=2, model_hits_there=1.))

    def test_weight_aligned_menu_control_does_not_confuse_frequency_with_battle(self):
        shared, wide, narrow = [0, BOWS, SCREENS], [0, BOWS, SCREENS, BOTH], [0, BOWS, BOTH]
        def script(job):
            if job['opponent'] == FOES[0] and not job['reverse']:
                return [step(BOWS, shared, screens=4)]*10
            return ([step(SCREENS, shared, screens=4)] +
                    [step(BOTH, wide, screens=4)]*5 + [step(BOWS, narrow, screens=4)]*4)
        train, dev = self.fill(script, script)
        self.heads(train, dev, .925)
        # Only the legal-set bits are read. The old within-menu objective
        # prefers screens for the shared set; this rule optimizes its global
        # evaluation mass instead, without reading any battle observation.
        choose = lambda r: BOTH if r['mask'][BOTH] and r['mask'][SCREENS] else BOWS
        out, _ = self.run_model(choose)
        group = out['dev']['controllable']['all']
        self.assertAlmostEqual(group['paired']['model-menu']['delta'], .175)
        self.assertEqual(group['aligned']['paired']['model-weighted_menu']['delta'], 0.)
        spec = dict(phases=['clone'], reference=FROZEN['reference'])
        frozen = policy_baseline.freeze(train, spec)
        with patch.object(evaluation, 'Frozen', return_value=Scorer(choose)):
            scored = evaluation.policy_report(spec, dev, controls=frozen)
        aligned = scored['menu_comparison']
        self.assertEqual(aligned['accuracy']['model'], scored['nontrivial_accuracy'])
        self.assertAlmostEqual(aligned['gain']['weighted_menu'], 0.)
        self.assertEqual(aligned['decisions'], len(dev['rows']))
        self.assertEqual(aligned['train'], shards.dataset_id(train))
        self.assertEqual(aligned['source_model'], digest(spec))
        self.assertIsNone(aligned['paid_production'])
        self.assertIsNone(aligned['terminal_return'])

    def test_option_only_control_explains_waiting_flag_gain(self):
        menu = [0, BOWS, SCREENS]
        script = lambda j: [step(BOWS, menu, waiting=True, screens=4),
                            step(SCREENS, menu, screens=4)]
        train, dev = self.fill(script, script)
        self.heads(train, dev, 1.)
        flag = COLUMNS.index('waiting_for_site')
        choose = lambda r: BOWS if any(o[0][flag] for o in r['state']['tables']['options']) else SCREENS
        rows = list(dev['rows'])
        self.assertEqual(len({digest([r['x'], r['mask']]) for r in rows}), 1)
        group = self.run_model(choose)[0]['dev']['controllable']['all']
        self.assertEqual(group['paired']['model-menu']['delta'], .5)
        self.assertEqual(group['aligned']['paired']['model-option_only']['delta'], 0.)
        self.assertEqual(group['aligned']['hits']['option_only']['action'], 1.)

    @unittest.skipUnless(find_spec('torch'), 'CPU checkpoint fixture requires torch')
    def test_frozen_train_controls_are_part_of_official_clone_assessment_not_gate(self):
        a, b = [0, BOWS, SCREENS], [0, BOWS, SCREENS, BOTH]
        script = lambda j: [FORCED, step(BOWS, a, screens=4), step(BOTH, b, screens=4)]
        train, dev = self.fill(script, script)
        ex, spec, _, completed = self.completed_clone_fixture(train, 'test-study')
        choose = lambda r: 0 if sum(r['mask']) == 1 else BOTH if r['mask'][BOTH] else BOWS
        with patch.object(ex, '_fit', side_effect=completed), \
                patch.object(evaluation, 'Frozen', return_value=Scorer(choose)):
            original = evaluation.policy_report(spec, dev)
            key = ex._fit_head('clone', [train, dev])
            self.assertEqual(ex._fit_head('clone', [train, dev]), key)
        root = self.home/'heads'/'clone'
        controls = archive.read(root/'menu-controls.json.gz')
        assessment = archive.read(root/'assessment.json.gz')
        gate = archive.read(root/'gate.json.gz')
        self.assertEqual(key, digest(spec))
        self.assertEqual(assessment['menu_comparison']['artifact'], digest(controls))
        self.assertEqual(assessment['menu_comparison']['accuracy']['model'], 1.)
        self.assertEqual(assessment['menu_comparison']['gain']['weighted_menu'], 0.)
        self.assertEqual(assessment['menu_comparison']['decisions'], 16)
        self.assertEqual(assessment['menu_comparison']['weight'], sum(
            r['weight'] for r in dev['rows'] if sum(r['mask']) > 1))
        self.assertEqual({k:v for k,v in original.items() if k != 'menu_comparison'},
                         {k:v for k,v in assessment.items() if k != 'menu_comparison'})
        self.assertEqual(gate['hold'], guards.imitation(original, screen=True))
        self.assertEqual(gate['hold'], [])  # unchanged historical gate, not evidence of strength
        # The held stage only applies the exact artifact bound by the already
        # published clone assessment. No regeneration of its table, and no
        # independently opened test partition.
        def training_only(split, task):
            self.assertEqual((split, task), ('train', 'clone'))
            return train
        with patch.object(ex, '_dataset', side_effect=training_only), \
                patch.object(policy_baseline, 'freeze', side_effect=AssertionError('refit controls')):
            self.assertEqual(ex._published_policy_controls(dev), controls)
        foreign = deepcopy(controls)
        foreign['seeds'].append(dev['audits'][0]['seed'])
        with self.assertRaisesRegex(ValueError, 'overlapping training families'):
            evaluation.policy_report(spec, dev, controls=foreign)
        with self.assertRaisesRegex(ValueError, 'only matching clone train'):
            policy_baseline.freeze(dev, spec)
        with self.assertRaisesRegex(ValueError, 'another clone'):
            evaluation.policy_report(dict(spec, something='other'), dev, controls=controls)
        # A newly sealed but different control table cannot replace the
        # deterministic train artifact, nor change a published assessment.
        file = root/'menu-controls.json.gz'
        changed = deepcopy(controls)
        changed['table']['menus'][0]['action'] = 0
        file.unlink()
        archive.write(file, changed)
        with self.assertRaisesRegex(ValueError, 'artifact digest mismatch'):
            ex._policy_controls(train, spec)
        with self.assertRaisesRegex(ValueError, 'artifact digest mismatch'):
            ex._published_policy_controls(dev)

    @unittest.skipUnless(find_spec('torch'), 'CPU checkpoint fixture requires torch')
    def test_published_control_loss_blocks_assessment_and_resume_until_restored(self):
        train, dev = self.fill()
        ex, spec, _, completed = self.completed_clone_fixture(train, 'publication-fixture')
        # Real clone publication and scoring; only the other two heads are
        # stubbed in this plumbing test. No training or test partition opens.
        def datasets(split, task):
            self.assertIn(split, ('train', 'dev'))
            return train if split == 'train' else dev
        def scorer(row):
            return 0
        with patch.object(ex, '_fit', side_effect=completed), \
                patch.object(evaluation, 'Frozen', return_value=Scorer(scorer)):
            ex._fit_head('clone', [train, dev])
        root = self.home/'heads'/'clone'
        path = root/'menu-controls.json.gz'
        contents = path.read_bytes()
        assessment_path, gate_path = root/'assessment.json.gz', root/'gate.json.gz'
        original_assessment, original_gate = assessment_path.read_bytes(), gate_path.read_bytes()
        proof = archive.read(assessment_path)['menu_comparison']['artifact']
        self.assertEqual(proof, digest(archive.read(path)))
        archive.write(self.home/'heads'/'value'/'baselines.json.gz', dict(train=shards.dataset_id(train)))
        published = self.home/'validation'/'valid.json.gz'
        restore = self.home/'validation'/'restored.json.gz'
        with patch.object(ex, '_dataset', side_effect=datasets), \
                patch.object(ex, '_value_report', return_value='value-fixture'), \
                patch.object(evaluation, 'q_report', return_value='intervention-fixture'), \
                patch.object(evaluation, 'Frozen', return_value=Scorer(scorer)), \
                patch.object(policy_baseline, 'freeze', side_effect=AssertionError('refit controls')):
            before = ex._assess(spec, 'dev', published)
            original_publication = published.read_bytes()
            self.assertEqual(before['clone']['menu_comparison']['artifact'], proof)
            path.unlink()
            # An already-bound artifact is not optional. In particular
            # neither a new assessment nor an old immutable file may be
            # published with a misleading "legacy unavailable" result.
            missing = self.home/'missing-validation'/'held.json.gz'
            with patch.object(evaluation, 'policy_report', side_effect=AssertionError('reported missing')):
                for target in (missing, published):
                    with self.assertRaisesRegex(ValueError, 'missing or non-ordinary frozen policy controls'):
                        ex._assess(spec, 'dev', target)
            self.assertFalse(missing.parent.exists())
            self.assertEqual(published.read_bytes(), original_publication)
            # Resuming an already published clone is not permission to
            # reconstruct the missing artifact, even from identical train.
            with patch.object(ex, '_fit', return_value=dict(model=spec)):
                with self.assertRaisesRegex(ValueError, 'missing or non-ordinary frozen policy controls'):
                    ex._fit_head('clone', [train, dev])
            self.assertFalse(path.exists())
            self.assertEqual(assessment_path.read_bytes(), original_assessment)
            self.assertEqual(gate_path.read_bytes(), original_gate)

            path.mkdir()  # directory at the expected filename
            with self.assertRaisesRegex(ValueError, 'non-ordinary frozen policy controls'):
                ex._assess(spec, 'dev', missing)
            path.rmdir()
            backup = self.home/'unrelated-controls.gz'
            backup.write_bytes(contents)
            try:
                path.symlink_to(backup)
            except OSError:
                # Some Windows test hosts lack symlink privileges; the
                # mandatory wrong-directory check above still runs.
                pass
            else:
                with self.assertRaisesRegex(ValueError, 'non-ordinary frozen policy controls'):
                    ex._assess(spec, 'dev', missing)
                path.unlink()
            path.write_bytes(b'not a gzip artifact')
            with self.assertRaises(OSError):
                ex._assess(spec, 'dev', missing)
            path.unlink()
            wrong = dict(archive.read(backup), train=digest('another-data'))
            archive.write(path, wrong)
            with self.assertRaisesRegex(ValueError, 'artifact digest mismatch'):
                ex._assess(spec, 'dev', missing)
            self.assertFalse(missing.exists())
            path.unlink()
            path.write_bytes(contents)
            # Restoration requires the original content, not re-learning.
            self.assertEqual(ex._assess(spec, 'dev', restore), before)
            self.assertEqual(restore.read_bytes(), original_publication)
            with patch.object(ex, '_fit', return_value=dict(model=spec)):
                self.assertEqual(ex._fit_head('clone', [train, dev]), digest(spec))
            self.assertEqual(path.read_bytes(), contents)

            # Genuine older assessments published all original policy scores
            # but no menu_comparison field. Remove only that field in this
            # fixture and bind the exact older-shaped assessment to its gate.
            old = archive.read(assessment_path)
            old.pop('menu_comparison')
            gate = archive.read(gate_path)

            def install_proof(report):
                assessment_path.unlink()
                gate_path.unlink()
                archive.write(assessment_path, report)
                archive.write(gate_path, dict(gate, assessment=digest(report)))

            path.unlink()
            for malformed in (None, {}, dict(artifact='not-a-digest')):
                install_proof(dict(old, menu_comparison=malformed))
                with self.assertRaisesRegex(ValueError, 'missing policy control lineage'):
                    ex._assess(spec, 'dev', missing)
                self.assertFalse(missing.exists())
            # Even a newly resealed, apparently bound artifact with wrong
            # training identity must not be considered valid.
            archive.write(path, wrong)
            fake_proof = dict(before['clone']['menu_comparison'], artifact=digest(wrong))
            install_proof(dict(old, menu_comparison=fake_proof))
            with self.assertRaisesRegex(ValueError, 'wrong frozen policy control provenance'):
                ex._assess(spec, 'dev', missing)
            self.assertFalse(missing.exists())
            path.unlink()
            install_proof(old)
            self.assertIsNone(ex._published_policy_controls(dev))
            legacy = ex._assess(spec, 'dev', self.home/'validation'/'legacy.json.gz')
            self.assertEqual(legacy['clone']['menu_comparison']['status'], 'unavailable')
            self.assertFalse(path.exists())
            with patch.object(ex, '_fit', side_effect=AssertionError('fit published legacy')):
                self.assertEqual(ex._fit_head('clone', [train, dev]), digest(spec))
            self.assertFalse(path.exists())
            assessment_path.unlink()
            with self.assertRaisesRegex(ValueError, 'missing or non-ordinary clone assessment'):
                ex._assess(spec, 'dev', missing)
            self.assertFalse(missing.exists())

    @unittest.skipUnless(find_spec('torch'), 'CPU checkpoint fixture requires torch')
    def test_gate_marker_prevents_any_write_or_fit_after_incomplete_publication(self):
        from training.loop import experiment
        train, dev = self.fill()
        alternate = self.build(self.home/'alternate-dev', 'dev',
                               lambda job: [step(SCREENS, [0, SCREENS])]*2)
        self.assertNotEqual(shards.dataset_id(dev), shards.dataset_id(alternate))
        ex, spec, _, completed = self.completed_clone_fixture(train, 'gate-state-fixture')
        root = self.home/'heads'/'clone'
        def datasets(split, task):
            self.assertIn(split, ('train', 'dev'))
            return train if split == 'train' else held[0]
        held = [dev]
        with patch.object(ex, '_fit', side_effect=completed) as fit, \
                patch.object(evaluation, 'Frozen', return_value=Scorer(lambda r: 0)), \
                patch.object(policy_baseline, 'freeze', wraps=policy_baseline.freeze) as freeze:
            self.assertEqual(ex._fit_head('clone', [train, dev]), digest(spec))
            self.assertEqual((fit.call_count, freeze.call_count), (1, 1))  # truly unpublished
        files = {name: root/(name+'.json.gz') for name in
                 ('gate', 'model', 'assessment', 'menu-controls', 'final', 'epoch-000001')}
        original = {k: p.read_bytes() for k,p in files.items()}
        def snapshot():
            return {k: ('link', str(p.readlink())) if p.is_symlink() else
                    ('file', p.read_bytes()) if p.is_file() else
                    ('directory',) if p.is_dir() else ('missing',) for k,p in files.items()}
        archive.write(self.home/'heads'/'value'/'baselines.json.gz', dict(train=shards.dataset_id(train)))
        ready = self.home/'validation'/'first.json.gz'
        blocked = self.home/'new-validation'/'held.json.gz'
        restored = self.home/'validation'/'restored.json.gz'
        with patch.object(ex, '_dataset', side_effect=datasets), \
                patch.object(ex, '_value_report', return_value='value-fixture'), \
                patch.object(evaluation, 'q_report', return_value='q-fixture'), \
                patch.object(evaluation, 'Frozen', return_value=Scorer(lambda r: 0)):
            before = ex._assess(spec, 'dev', ready)
            publication = ready.read_bytes()

            def refuse(fragment, target=dev, error=ValueError):
                state = snapshot()
                held[0] = target
                # Instrument the actual stage to prove no late error after
                # an immutable write, and no re-fit or chosen control.
                with patch.object(ex, '_fit', side_effect=AssertionError('fit after gate')), \
                        patch.object(policy_baseline, 'freeze', side_effect=AssertionError('refreeze after gate')), \
                        patch.object(experiment, 'write', side_effect=AssertionError('write after gate')), \
                        patch.object(evaluation, 'policy_report', side_effect=AssertionError('evaluate after invalid gate')):
                    with self.assertRaisesRegex(error, fragment):
                        ex._fit_head('clone', [train, target])
                    with self.assertRaisesRegex(error, fragment):
                        ex._assess(spec, 'dev', blocked)
                self.assertEqual(snapshot(), state)
                self.assertEqual(ready.read_bytes(), publication)
                self.assertFalse(blocked.parent.exists())
                held[0] = dev

            # The original gate still exists; neither the missing pair nor
            # a different valid held dataset permits a new publication.
            files['assessment'].unlink()
            files['menu-controls'].unlink()
            refuse('missing or non-ordinary clone assessment', target=alternate)
            refuse('missing or non-ordinary clone assessment')
            files['assessment'].write_bytes(original['assessment'])
            files['menu-controls'].write_bytes(original['menu-controls'])
            refuse('mismatched development assessment', target=alternate)
            for name, reason in (
                    ('model', 'missing or non-ordinary clone model'),
                    ('assessment', 'missing or non-ordinary clone assessment'),
                    ('menu-controls', 'missing or non-ordinary frozen policy controls')):
                with self.subTest(name=name):
                    files[name].unlink()
                    refuse(reason)
                    files[name].write_bytes(original[name])
            files['assessment'].unlink()
            files['assessment'].mkdir()
            refuse('non-ordinary clone assessment')
            files['assessment'].rmdir()
            backup = self.home/'outside-assessment.gz'
            backup.write_bytes(original['assessment'])
            try:
                files['assessment'].symlink_to(backup)
            except OSError:
                pass  # mandatory directory case also covers non-regular path
            else:
                refuse('non-ordinary clone assessment')
                files['assessment'].unlink()
            files['assessment'].write_bytes(b'not a gzip file')
            refuse('Not a gzipped file', error=OSError)
            files['assessment'].unlink()
            archive.write(files['assessment'], dict(model=digest(spec), dataset=shards.dataset_id(alternate)))
            refuse('artifact digest mismatch')
            files['assessment'].write_bytes(original['assessment'])
            files['gate'].write_bytes(b'invalid gate')
            refuse('Not a gzipped file', error=OSError)
            files['gate'].unlink()
            files['gate'].mkdir()
            refuse('non-ordinary clone gate')
            files['gate'].rmdir()
            try:
                files['gate'].symlink_to(self.home/'missing-gate-target')
            except OSError:
                pass
            else:
                # A dangling marker must not be interpreted as "unpublished".
                refuse('non-ordinary clone gate')
                files['gate'].unlink()
            files['gate'].write_bytes(original['gate'])
            # Exact restoration is a read-only resume, with byte-identical
            # evaluation. The gate marker prevents even a benign redo.
            with patch.object(ex, '_fit', side_effect=AssertionError('fit after restore')), \
                    patch.object(policy_baseline, 'freeze', side_effect=AssertionError('refreeze after restore')):
                self.assertEqual(ex._fit_head('clone', [train, dev]), digest(spec))
                self.assertEqual(ex._assess(spec, 'dev', restored), before)
            self.assertEqual(restored.read_bytes(), publication)
            self.assertEqual({k:p.read_bytes() for k,p in files.items()}, original)
            # Before the last marker is published, existing matching partial
            # results can still be completed; no held-derived control.
            files['gate'].unlink()
            with patch.object(ex, '_fit', side_effect=completed), \
                    patch.object(policy_baseline, 'freeze', side_effect=AssertionError('refreeze partial')):
                self.assertEqual(ex._fit_head('clone', [train, dev]), digest(spec))
            self.assertEqual({k:p.read_bytes() for k,p in files.items()}, original)

    @unittest.skipUnless(find_spec('torch'), 'CPU checkpoint fixture requires torch')
    def test_published_clone_resume_checks_complete_legacy_fit_identity(self):
        import torch
        from training.loop import experiment, learner
        train, dev = self.fill()
        # A genuinely different, valid train shard under the same protocol,
        # families and sample counts. Only the teacher choices change.
        alternate = self.build(self.home/'alternate-train', 'train', lambda j: [
            FORCED, OPENING, WAITING, step(SCREENS, [0, BOWS, SCREENS, BOTH], screens=4)])
        ex, spec, final, completed = self.completed_clone_fixture(train, 'legacy-fit-identity')
        cfg = ex._settings('clone')
        self.assertNotEqual(shards.dataset_id(train), shards.dataset_id(alternate))
        self.assertEqual(learner.prepare(alternate, cfg), final['counts'])
        self.assertEqual(learner.protocol(alternate, cfg, None)['settings'], final['plan']['settings'])
        # Exercise the real ordinary completed-resume path as an independent
        # control. It must return the finished checkpoint without optimizing,
        # and reject the other training data despite identical counts.
        with patch.object(torch.optim, 'AdamW', side_effect=AssertionError('optimizer in fixture')):
            self.assertEqual(learner.fit(train, cfg, resume=final), final)
            with self.assertRaisesRegex(ValueError, 'different fit protocol'):
                learner.fit(alternate, cfg, resume=final)
        with patch.object(ex, '_fit', side_effect=completed), \
                patch.object(evaluation, 'Frozen', return_value=Scorer(lambda r: 0)):
            ex._fit_head('clone', [train, dev])
        root = self.home/'heads'/'clone'
        path = {k: root/(k+'.json.gz') for k in ('gate','model','assessment','menu-controls','final','epoch-000001')}
        original = {k:p.read_bytes() for k,p in path.items()}
        def contents():
            return {p.name:p.read_bytes() for p in root.iterdir() if p.is_file()}
        def replace(p, value):
            p.unlink(missing_ok=True)
            archive.write(p, value)
        def checked(target, message=None, error=ValueError):
            before = contents()
            # No writes, optimizer, existing fitting entry, or re-learning
            # of the controls may be reached even on successful recovery.
            with patch.object(ex, '_fit', side_effect=AssertionError('fit after publication')), \
                    patch.object(learner, 'fit', side_effect=AssertionError('learner fit on resume')), \
                    patch.object(torch.optim, 'AdamW', side_effect=AssertionError('optimizer on resume')), \
                    patch.object(policy_baseline, 'freeze', side_effect=AssertionError('refreeze')), \
                    patch.object(experiment, 'write', side_effect=AssertionError('published write')):
                if message is None:
                    self.assertEqual(ex._fit_head('clone', [target, dev]), digest(spec))
                else:
                    with self.assertRaisesRegex(error, message):
                        ex._fit_head('clone', [target, dev])
            self.assertEqual(contents(), before)

        # A modern proof and a complete original fit state are both required.
        checked(train)
        checked(alternate, 'wrong frozen policy control provenance')
        path['final'].unlink()
        checked(train, 'missing or non-ordinary published final fit')
        path['final'].write_bytes(original['final'])

        # Older published assessments had no menu proof but retained the
        # very same immutable final and checkpoint produced by the fit stage.
        old_report = archive.read(path['assessment'])
        old_report.pop('menu_comparison')
        old_gate = archive.read(path['gate'])
        replace(path['assessment'], old_report)
        replace(path['gate'], dict(old_gate, assessment=digest(old_report)))
        path['menu-controls'].unlink()
        legacy = {k:p.read_bytes() for k,p in path.items() if p.is_file()}
        checked(alternate, 'different fit protocol')
        checked(train)
        self.assertIsNone(ex._published_policy_controls(dev))
        self.assertFalse(path['menu-controls'].exists())
        seed = ex.p['learner']['seed']
        ex.p['learner']['seed'] += 1
        try:
            checked(train, 'different fit protocol')
        finally:
            ex.p['learner']['seed'] = seed
        # Missing, non-ordinary or inconsistent immutable records cannot
        # be repaired by an old gate. Exact restoration is sufficient.
        for key, message in (('final','missing or non-ordinary published final fit'),
                             ('epoch-000001','missing published clone checkpoint')):
            path[key].unlink()
            checked(train, message)
            path[key].mkdir()
            checked(train, 'non-ordinary published')
            path[key].rmdir()
            path[key].write_bytes(b'invalid gzip')
            checked(train, 'Not a gzipped file', OSError)
            path[key].write_bytes(legacy[key])
        unexpected = root/'epoch-000002.json.gz'
        unexpected.write_bytes(legacy['epoch-000001'])
        checked(train, 'wrong published clone checkpoint epoch')
        unexpected.unlink()
        replace(path['final'], dict(final, finished=False))
        checked(train, 'mismatched immutable final checkpoint')
        path['final'].write_bytes(legacy['final'])

        def install_pair(state):
            for key in ('final', 'epoch-000001'):
                replace(path[key], state)
        for field, value in (('torch','different-torch'), ('initial',digest('different start')),
                             ('settings',dict(final['plan']['settings'], lr=.001))):
            with self.subTest(protocol=field):
                install_pair(dict(final, plan=dict(final['plan'], **{field:value})))
                checked(train, 'different fit protocol')
        install_pair(dict(final, counts=dict(final['counts'], samples=final['counts']['samples']+1)))
        checked(train, 'different fit protocol')
        for change in (dict(updates=final['updates']+1), dict(curve=[]), dict(epoch=0)):
            install_pair(dict(final, **change))
            checked(train, 'invalid continuation')
        for change in (dict(finished=False), dict(kl_stop=True)):
            install_pair(dict(final, **change))
            checked(train, 'published clone checkpoint not finished')

        # Both fit copies agree, but the model must still match the gate.
        altered = deepcopy(spec)
        altered['tensors']['reference.outcomes.bias'][0] += .25
        changed_state = dict(final, model=altered)
        install_pair(changed_state)
        checked(train, 'mismatched published final model')
        # Even mutually resealed, matching gate/model/assessment/final
        # cannot bypass the original deterministic unrelated-weight guard.
        for model, message in ((altered, 'unrelated weights changed'),
                               (dict(spec, temperature=2.), 'invalid continuation'),
                               (dict(spec, phases=['clone','value']), 'wrong clone assessment')):
            install_pair(dict(final, model=model))
            key = digest(model)
            changed_report = dict(old_report, model=key)
            replace(path['model'], model)
            replace(path['assessment'], changed_report)
            replace(path['gate'], dict(old_gate, model=key, assessment=digest(changed_report)))
            checked(train, message)
        for key, blob in legacy.items():
            path[key].write_bytes(blob)
        checked(train)
        self.assertEqual({k:p.read_bytes() for k,p in path.items() if p.is_file()}, legacy)
        self.assertFalse(path['menu-controls'].exists())

    def test_policy_control_support_and_single_family_interval(self):
        rows = [dict(self.row(f, BOWS, (0, BOWS)), option_key=digest('common'))
                for f in 'abcdefgh']
        rows.append(dict(self.row('a', SCREENS, (0, SCREENS)), option_key=digest('rare')))
        controls = policy_baseline.Controls(policy_baseline.learn(rows, [1.]*len(rows)))
        self.assertEqual(controls.choices(rows[0])['menu_support'], 'sufficient_support')
        self.assertEqual(controls.choices(rows[-1])['menu_support'], 'low_support')
        unseen = dict(self.row('z', BOTH, (0, BOTH), split='dev'), option_key=digest('unseen'))
        self.assertEqual(controls.choices(unseen)['menu_support'], 'unseen')
        paired = tool._paired([dict(family='one', match=f'm{i}', teacher=BOWS,
                                   model=BOWS, menu=SCREENS) for i in range(3)], 'model', 'menu', 100)
        self.assertEqual((paired['delta'], paired['openings'], paired['low'], paired['high']),
                         (1., 1, None, None))
        self.fill(dev=lambda j: [OPENING, step(SCOUTS, [0, SCOUTS])])
        coverage = tool.diagnose(self.home)['dev']['controllable']['all']['aligned']['menu_support']
        self.assertEqual({k:v['decisions'] for k,v in coverage.items()}, dict(low_support=8, unseen=8))

    def test_published_accuracy_is_bounded_and_wrong_support_named(self):
        train, dev = self.fill()
        for bad in ('not numeric', True, -1., 1.01, None):
            with self.subTest(bad=bad):
                self.heads(train, dev, bad)
                with patch.object(tool, 'open_scorer', return_value=Scorer(lambda r: 0)):
                    self.refuse('^clone (model|assessment): .*published.*accuracy', model=True)

    def test_production_policy_report_rejects_malformed_distributions(self):
        _, dev = self.fill()
        spec = dict(phases=['clone'], reference=FROZEN['reference'])
        n = len(LABELS)
        for probs in ([5.]+[0.]*(n-1), [float('nan')]*n, [0.]*n, [.1]+[0.]*(n-1),
                      [1.000001]+[0.]*(n-1), [True]+[0.]*(n-1),
                      [.9]+[0.]*(n-2)+[.1]):
            with self.subTest(probs=probs), patch.object(evaluation, 'Frozen',
                    return_value=SimpleNamespace(many=lambda batch: [dict(pi=probs)]*len(batch))):
                with self.assertRaisesRegex(ValueError, 'invalid policy probabilities|illegal policy action'):
                    evaluation.policy_report(spec, dev)
        with patch.object(evaluation, 'Frozen', return_value=Scorer(lambda r: 0)):
            self.assertGreaterEqual(evaluation.policy_report(spec, dev)['log_loss'], 0.)

    def test_unseen_menus_fall_back_to_train_and_stay_counted(self):
        # Development always wants scouts, which training never offered.
        dev = [OPENING, step(SCOUTS, [0, BOWS, SCOUTS]), step(SCOUTS, [0, SCOUTS])]
        self.fill(dev=lambda j: dev)
        out = tool.diagnose(self.home)
        group = out['dev']['controllable']['all']
        self.assertEqual(group['menu_coverage'], {
            'seen_menu': dict(decisions=8, openings=2, share=.333333),
            'unseen_menu_prior': dict(decisions=8, openings=2, share=.333333),
            'unseen_menu_no_teacher_action': dict(decisions=8, openings=2, share=.333333)})
        self.assertEqual(sum(v['decisions'] for v in group['menu_coverage'].values()), group['decisions'])
        self.assertEqual(out['menu_prior']['unseen_in_train'], [
            dict(menu=[0, BOWS, SCOUTS], action=BOWS, source='unseen_menu_prior', decisions=8, openings=2),
            dict(menu=[0, SCOUTS], action=0, source='unseen_menu_no_teacher_action', decisions=8, openings=2)])
        self.assertEqual(group['hits']['menu']['action'], .333333)
        self.assertEqual((group['seen_menus']['decisions'], group['seen_menus']['openings'],
                          group['seen_menus']['paired']['menu-delegate']['delta']), (8, 2, 1.))

    def test_no_seen_menu_leaves_the_covered_comparison_unknown(self):
        self.fill(dev=lambda j: [step(SCREENS, [0, SCREENS])])
        group = tool.diagnose(self.home)['dev']['controllable']['all']
        self.assertEqual(group['seen_menus'], dict(decisions=0, openings=0, paired=None))

    def test_menus_are_learned_on_train_alone(self):
        self.sample('train')
        reports = []
        for teacher in (BOWS, SCREENS):
            shutil.rmtree(self.home/'reference'/'dev', ignore_errors=True)
            self.sample('dev', lambda j, k=teacher: [step(k, [0, BOWS, SCREENS, BOTH])])
            reports.append(tool.diagnose(self.home))
        self.assertEqual(reports[0]['menu_prior'], reports[1]['menu_prior'])
        self.assertEqual([r['dev']['controllable']['all']['hits']['menu']['action'] for r in reports], [0., 0.])
        for split in ('dev', 'calibration', 'test'):
            with self.assertRaisesRegex(ValueError, 'only use train'):
                tool.learn_menus([self.row('a', BOWS, (0, BOWS)), self.row('b', BOWS, (0, BOWS), split)], len(LABELS))

    @staticmethod
    def row(family, teacher, legal, split='train', match=None):
        return dict(family=family, match=match or family, split=split, controllable=len(legal) > 1,
                    teacher=teacher, legal=legal)

    def test_menu_order_ties_and_opening_size(self):
        size, menu = len(LABELS), (0, BOWS, SCREENS)
        rows = [self.row('a', SCREENS, menu), self.row('b', BOWS, menu[::-1]), self.row('c', 0, (0,))]
        for part in (rows, rows[::-1]):
            best, table = tool.learn_menus(part, size)
            self.assertEqual(best, {menu: BOWS})    # one key, and a tie goes to the lower action
            self.assertEqual((table[0]['decisions'], table[0]['share'], table[0]['teacher']),
                             (2, .5, {str(BOWS): 1, str(SCREENS): 1}))
        for legal in (menu, menu[::-1], (BOWS, 0, SCREENS)):
            self.assertEqual(tool.guess_menu(best, [0], {0}, legal, size), (BOWS, 'seen_menu'))
        # A subset or a superset is another menu.
        self.assertEqual(tool.guess_menu(best, [BOWS, 0], {BOWS}, (BOWS, 0), size), (BOWS, 'unseen_menu_prior'))
        # Nine decisions of one opening, in one game or in three, do not outvote two openings.
        for games_ in (1, 3):
            rows = [self.row('a', BOWS, menu, match=f'a{i % games_}') for i in range(9)]
            rows += [self.row(f, SCREENS, menu) for f in 'bc']
            best, table = tool.learn_menus(rows, size)
            self.assertEqual((best[menu], round(table[0]['share'], 6)), (SCREENS, .666667))
        with self.assertRaisesRegex(ValueError, 'offers a choice'):
            tool.learn_menus([self.row('a', 0, (0,))], size)

    def test_broken_menus_and_labels_are_refused(self):
        for legal in (None, [], (), 'menu', {0, BOWS}):
            with self.subTest(legal=legal), self.assertRaisesRegex(ValueError, 'missing or empty legal menu'):
                tool.menu_key(legal, len(LABELS))
        for legal in ([BOWS], [0, BOWS, BOWS], [0, -1], [0, len(LABELS)], [0, True], [0, 1.], [0, None]):
            with self.subTest(legal=legal), self.assertRaisesRegex(ValueError, 'invalid legal menu'):
                tool.menu_key(legal, len(LABELS))
        good = dict(family='f', match='m', split='dev', tick=0, weight=1., expert=BOWS, x=[0.]*STATE,
                    mask=[k in (0, BOWS) for k in range(len(LABELS))], state=state(OPENING))
        opponents, labels = dict(m=FOES[0]), tuple(map(tuple, LABELS))
        self.assertEqual(tool.observe(dict(rows=[good]), opponents, labels)[0]['legal'], (0, BOWS))
        for changes, message in ((dict(state=dict(good['state'], choices=[])), 'empty legal menu'),
                                 (dict(state=dict(good['state'], choices=None)), 'missing or empty'),
                                 (dict(state=dict(good['state'], choices=[BOWS, 0])), 'menu and mask differ'),
                                 (dict(state=dict(good['state'], choices=[0, SCREENS])), 'menu and mask differ'),
                                 (dict(expert=None), 'no legal teacher'), (dict(expert=SCREENS), 'no legal teacher')):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                tool.observe(dict(rows=[good, dict(good, **changes)]), opponents, labels)

    def test_broken_scorers_are_refused(self):
        train, dev = self.fill()
        self.heads(train, dev, 1.)
        n = len(LABELS)

        def crash(batch):
            raise RuntimeError('frozen scorer failed')
        for many, message in (
                (crash, 'frozen scorer failed'), (lambda b: [], 'argument 2 is shorter'),
                (lambda b: [None]*len(b), 'no policy output'), (lambda b: [{}]*len(b), 'no policy output'),
                (lambda b: [dict(pi=[1.])]*len(b), 'policy and menu differ'),
                (lambda b: [dict(pi=[float('nan')]*n)]*len(b), 'invalid policy probabilities'),
                (lambda b: [dict(pi=[0.]*n)]*len(b), 'invalid policy probabilities'),
                (lambda b: [dict(pi=[2., -1.]+[0.]*(n-2))]*len(b), 'invalid policy probabilities'),
                (lambda b: [dict(pi=[1.00005]+[0.]*(n-1))]*len(b), 'invalid policy probabilities'),
                (lambda b: [dict(pi=[1.000001]+[0.]*(n-1))]*len(b), 'invalid policy probabilities'),
                (lambda b: [dict(pi=[.99995]+[0.]*(n-1))]*len(b), 'invalid policy probabilities'),
                (lambda b: [dict(pi=[.9]+[0.]*(n-2)+[.1])]*len(b), 'illegal policy action')):
            with self.subTest(message=message), \
                    patch.object(tool, 'open_scorer', lambda *_, f=many: SimpleNamespace(many=f)):
                self.refuse('^dev decisions: .*'+message, model=True)

    def test_right_line_is_kept_apart_from_right_action(self):
        single = step(2, [0, 2, BOWS])
        with patch.dict(VALUES, {2: dict(bows=.2)}):
            self.fill(dev=lambda j: [single])
        hits = tool.diagnose(self.home)['dev']['controllable']['all']['hits']['prior']
        self.assertEqual((hits['action'], hits['line']), (0., 1.))
        self.assertEqual([tool.intent(x) for x in (('base', 'base'), ('base', 'attack'), ('mix_full', 'base'),
                                                   ('train:monk', 'base'), ('scout', 'defend'))],
                         ['delegate', 'posture', 'bows+screens', 'other', 'scouts'])

    def test_foreign_models_are_refused(self):
        train, dev = self.fill()
        for changes in (dict(spec=dict(phases=['clone', 'ppo'])), dict(spec=dict(reference=digest('x'))),
                        dict(plan=dict(data=shards.dataset_id(dev))), dict(final=dict(finished=False)),
                        dict(plan=dict(settings=dict(width=8, batch=4, device='cuda', epochs=3))),
                        dict(assessment=dict(dataset=shards.dataset_id(train))), dict(gate=dict(model=digest('x')))):
            with self.subTest(changes=changes):
                self.heads(train, dev, 1., **changes)
                self.refuse('^clone model: ', model=True)
        self.heads(train, dev, 1.)
        with patch.object(tool, 'open_scorer', lambda *_: Scorer(lambda r: SCOUTS)):
            self.refuse('illegal policy action', model=True)

    def test_unfinished_and_damaged_evidence(self):
        self.sample('train')
        self.refuse('^dev schedule: not finished')
        dev = self.sample('dev')
        tool.diagnose(self.home)
        self.refuse('^clone model: not finished', model=True)
        path = dev.root/(dev.index['chunks'][0]['key']+'.json.gz')
        good = path.read_bytes()
        body = json.loads(gzip.decompress(good))
        path.write_bytes(good[:len(good)//2])
        self.refuse('^dev clone data: ')
        # Edited labels no longer match the key in the index, even if resealed.
        body = deepcopy(archive.unseal(body))
        body['rows'][1]['expert'] = 0
        path.unlink()
        archive.write(path, body)
        self.refuse('^dev clone data: ')
        path.write_bytes(good)
        tool.diagnose(self.home)

    def test_evidence_of_another_study(self):
        self.fill()
        path = self.home/'protocol.json.gz'
        for changes, message in ((dict(engine=digest('x')), 'train schedule: '),
                                 (dict(reference=digest('x')), 'train clone data: '),
                                 (dict(plan=dict(PLAN, known=FOES[:1])), 'train schedule: ')):
            path.unlink()
            archive.write(path, dict(FROZEN, **changes))
            self.refuse('^'+message)

    def test_menu_labels_must_match_the_frozen_list(self):
        swapped = list(LABELS)
        swapped[BOWS], swapped[SCREENS] = swapped[SCREENS], swapped[BOWS]
        self.sample('train', labels=swapped)
        self.sample('dev')
        self.refuse('^train decisions: .*menu labels')

    def test_only_clone_evidence_is_opened_and_nothing_is_written(self):
        train, dev = self.fill()
        self.heads(train, dev, 1.)
        for name in ('reference/test/results', 'reference/calibration/results', 'validation/league/results',
                     'policy/update-00001/results', 'heads/value/model', 'heads/q/model',
                     'reference/train/datasets/value/index', 'reference/dev/datasets/q/index'):
            path = self.home/(name+'.json.gz')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'never open')

        def tree():
            return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                    for p in self.home.rglob('*')}
        before, opened, real = tree(), set(), gzip.open

        def spy(path, *args, **kwargs):
            opened.add(Path(path).relative_to(self.home).as_posix())
            return real(path, *args, **kwargs)
        with patch.object(gzip, 'open', spy):
            self.run_model(lambda r: 0)
        self.assertEqual(tree(), before)
        allowed = {'protocol.json.gz', *(f'heads/clone/{k}.json.gz' for k in ('model', 'final', 'assessment', 'gate'))}
        for split in ('train', 'dev'):
            allowed |= {f'reference/{split}/{k}.json.gz' for k in ('schedule', 'results')}
            root = self.home/'reference'/split
            for result in archive.read(root/'results.json.gz'):
                allowed |= {f'reference/{split}/games/{result["artifact"]}/{k}.json.gz'
                            for k in ('summary', 'recording')}
        self.assertTrue(allowed <= opened)
        self.assertTrue(all(p.startswith(('reference/train/datasets/clone/', 'reference/dev/datasets/clone/'))
                            for p in opened-allowed))
        with self.assertRaisesRegex(ValueError, 'only train or dev'):
            tool.load(self.home, FROZEN, 'test')

    def test_command_line_without_torch_or_simulator(self):
        self.fill()
        block = ("import runpy, sys; sys.modules['torch'] = sys.modules['sim'] = None; "
                 "sys.argv = ['x', *sys.argv[1:]]; "
                 "runpy.run_module('tools.loop_policy_diagnosis', run_name='__main__')")
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING='utf8')

        def call(*args):
            p = subprocess.run([sys.executable, '-c', block, *map(str, args)], cwd=ROOT, env=env,
                               capture_output=True, encoding='utf8', timeout=60)
            self.assertEqual(p.stderr, '')
            return p.returncode, json.loads(p.stdout)
        status, out = call(self.home)
        self.assertEqual((status, out['mode'], out['schema']), (0, 'data', tool.SCHEMA))
        status, out = call(self.home/'nowhere')
        self.assertEqual((status, out['error']), (2, 'protocol: not finished: file missing'))
        status, out = call(self.home, '--model')
        self.assertEqual((status, set(out)), (2, {'schema', 'error'}))
        self.assertNotIn('private-place', json.dumps(out))
        train, dev = (shards.open_index(self.home/'reference'/k/'datasets'/'clone') for k in ('train', 'dev'))
        self.heads(train, dev, 1.)
        self.assertEqual(call(self.home, '--model'),
                         (2, dict(schema=tool.SCHEMA, error='inference: cannot import torch, --model needs torch')))

    def test_main_reports_failures_as_json(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(tool.main([str(self.home)]), 2)
        self.assertEqual(json.loads(out.getvalue())['error'], 'train schedule: not finished: file missing')


if __name__ == '__main__':
    unittest.main()

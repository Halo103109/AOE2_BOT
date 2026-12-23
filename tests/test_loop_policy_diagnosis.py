"""Policy diagnosis on synthetic archives. No simulator, torch, fit or recorded game."""
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
from importlib.util import module_from_spec, spec_from_file_location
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

from training.loop import archive, games, shards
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


def step(teacher, legal, *, screens=0, spears=0, waiting=False, base=None):
    """One decision. waiting: production lines are busy, so nothing can be sent now."""
    return dict(teacher=teacher, legal=legal, screens=screens, spears=spears, waiting=waiting, base=base or {})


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
        for name in ('screens', 'spears'):
            x[FIELDS.index('visible_'+name)-len(FIELDS)] = s[name]/20
        rows.append(dict(ids, tick=30*i, id=digest([match, i]), x=x, state=state(s, labels),
                         mask=[k in s['legal'] for k in range(len(LABELS))], expert=s['teacher']))
    audit = dict(ids, count=len(rows), continuation=digest('c'), stop=stop, receipt=digest('r'),
                 controller=digest('rule'))
    evidence = dict(match=match)
    return dict(inputs=dict(clone=[(rows, audit)]), evidence=evidence, summary=dict(
        job=job, pool=pool.identity, engine=pool.engine, source='sim', match=match, hash=digest(['h', match]),
        seconds=stop/2, status='win', winners=[job['seat']], probes=[], evidence=digest(evidence),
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
        self.assertEqual(sizes, dict(
            controllable=24, switch=16, switch_now=8, first_switch=8, first_switch_now=8, combined_spears=0,
            combined_no_spears=16, combined_few_screens=0, teacher_changed=8))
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

    def test_phases_use_the_last_contact_and_the_clock_of_the_case(self):
        def rows(match):
            seen = {30: True, 60: True}
            return [dict(match=match, tick=t, visible=seen.get(t, False)) for t in (0, 30, 60, 61, 180, 181, 300, 301)]
        out = rows('slow')+rows('fast')
        jobs = {k: dict(case=dict(game=g)) for k, g in (('slow', {}), ('fast', dict(hz=4)))}
        tool._phases(out[::-1], jobs)
        early = ['never_seen', 'visible', 'visible', 'recent_drop', 'recent_drop']
        self.assertEqual([r['phase'] for r in out[:8]], early+['older_drop']*3)
        self.assertEqual([r['phase'] for r in out[8:]], early+['recent_drop']*2+['older_drop'])

    def test_intents_below_three_visible_screens(self):
        menu = [0, BOWS, SCREENS]
        # Bows again as soon as fewer than three are visible. A forced sighting still starts the clock.
        script = [step(SCREENS, menu), step(0, [0], screens=3), step(BOWS, menu, screens=2),
                  step(0, menu, base=dict(bows=.2)), step(BOWS, [0, BOWS])]
        train, dev = self.fill(dev=lambda j: script if j['opponent'] == FOES[0] else [OPENING])
        self.heads(train, dev, 1.)
        out, _ = self.run_model(lambda r: SCREENS if r['mask'][SCREENS] else 0)
        drop, never = (out['after_contact']['dev'][k] for k in ('recent_drop', 'never_seen'))
        self.assertEqual({k: drop['all'][k] for k in ('decisions', 'games', 'openings', 'offered')},
                         dict(decisions=12, games=4, openings=2, offered=dict(bows=12, counter=8, both=8)))
        teacher = drop['all']['intents']['teacher']
        self.assertEqual({k: v['decisions'] for k, v in teacher.items()}, dict(bows=8, delegate=4))
        self.assertEqual(drop['all']['delegated_orders']['teacher'], dict(bows=4))
        self.assertEqual({k: v['decisions'] for k, v in drop['all']['intents']['model'].items()},
                         dict(counter=8, delegate=4))
        self.assertEqual(set(drop['all']['intents']), {'teacher', 'prior', 'mask', 'model'})
        self.assertEqual((drop[FOES[1]]['decisions'], never[FOES[0]]['decisions'], never[FOES[1]]['decisions']),
                         (0, 4, 4))
        self.assertEqual(set(never[FOES[0]]['intents']['teacher']), {'counter'})
        self.assertEqual(set(out['after_contact']['train']['never_seen']['all']['intents']), {'teacher'})
        self.assertEqual([tool.side(LABELS[k]) for k in (0, 1, 5, 6, 7, 8, 10, BOTH)],
                         ['delegate', 'other', 'bows+counter', 'bows', 'counter', 'counter', 'other', 'counter'])

    def test_combined_groups_split_on_spears_and_changes_skip_forced(self):
        menu = [0, BOWS, SCREENS, BOTH]
        script = [step(BOWS, menu, screens=2, spears=1), step(SCREENS, menu, screens=3, spears=1),
                  FORCED, step(SCREENS, [0, BOWS, SCREENS], screens=3, spears=1),
                  step(BOTH, menu, screens=3), step(BOTH, menu, screens=3, waiting=True), step(BOWS, menu)]
        train, dev = self.fill(dev=lambda j: script)
        self.heads(train, dev, 1.)
        # Ignores spears: always the usual counter when it is legal.
        out, _ = self.run_model(lambda r: BOTH if r['mask'][BOTH] else SCREENS if r['mask'][SCREENS] else 0)
        got = {k: out['data']['dev']['strata'][k]['all'] for k in tool.STRATA[-4:]}
        lines = {k: {n: v['decisions'] for n, v in g['teacher'].items()} for k, g in got.items()}
        self.assertEqual(lines, dict(
            combined_spears=dict(screens=8), combined_no_spears={'screens+scouts': 16},
            combined_few_screens=dict(bows=16), teacher_changed={'screens': 8, 'screens+scouts': 8, 'bows': 8}))
        hits = {k: out['dev'][k]['all']['hits']['model']['action'] for k in lines}
        self.assertEqual(hits, dict(combined_spears=0., combined_no_spears=1., combined_few_screens=0.,
                                    teacher_changed=.333333))
        self.assertEqual(out['dev']['combined_spears'][FOES[0]]['decisions'], 4)

    def test_mask_table_weighs_openings_and_breaks_ties(self):
        def rows(*parts, legal=(0, BOWS, SCREENS)):
            return [dict(family=f, match=f, controllable=len(legal) > 1, teacher=k, legal=legal)
                    for f, k, n in parts for _ in range(n)]
        long = rows(('a', BOWS, 9), ('b', SCREENS, 1), ('c', SCREENS, 1))
        tie = rows(('a', SCREENS, 5), ('b', BOWS, 1), legal=(0, BOWS, SCREENS, BOTH))
        forced = rows(('a', 0, 4), legal=(0,))
        for part in (long+tie+forced, (long+tie+forced)[::-1]):
            self.assertEqual(tool.learn_masks(part), {(0, BOWS, SCREENS): SCREENS, (0, BOWS, SCREENS, BOTH): BOWS})

    def test_mask_alone_may_beat_the_prior(self):
        # The favourite overall is BOTH, but one menu always led to bows, one is new.
        odd, new = step(BOWS, [0, BOWS, BOTH]), step(SCREENS, [0, SCREENS, BOTH])
        train, dev = self.fill(train=lambda j: [CONTACT, CONTACT, odd], dev=lambda j: [CONTACT, odd, odd, new])
        self.heads(train, dev, .75)
        out, _ = self.run_model(lambda r: r['expert'] if r['mask'][BOWS] else BOTH)
        self.assertEqual(out['mask'], dict(learned_from='train decisions with a choice', menus=2, fallback='prior'))
        group = out['dev']['controllable']['all']
        self.assertEqual(group['mask_seen_in_train'], dict(decisions=24, openings=2, share=.75, action=1.))
        self.assertEqual([group['hits'][k]['action'] for k in ('prior', 'mask', 'model')], [.25, .75, .75])
        self.assertEqual([group['paired'][k]['delta'] for k in ('mask-prior', 'model-prior', 'model-mask')],
                         [.5, .5, 0.])
        self.assertEqual(set(group['paired']['model-mask']['by_opening'].values()), {0.})
        self.assertEqual(group['beyond_mask'], dict(same_as_mask=1., mask_missed=8, openings=2, model_hits_there=0.))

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

"""Handwritten records only. No session, collection, replay, teacher or training."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from hashlib import sha256
import gzip
from importlib.util import find_spec
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pi_audit import __main__ as cli, diagnose, verified
from pi_match import contract as c, metrics
from training.loop import actions, archive, identity, observation as obs, pool, predict, representation as rep, response
from training.loop.protocol import digest, encode, sealed, unseal

SETTINGS = dict(book=dict(stock=[0]*4), rules={}, source='diagnostic', tasks=[], period=15, economy_s=600)


def _seat(tick, previous, choices):
    last = previous['action'] if previous else -1
    tags = actions.ACTIONS[last] if previous else ('', '')
    frame = [0.]*len(obs.FIELDS)
    frame[0] = tick/2/3600
    frame[-3:] = [last/40 if previous else -1, .25 if previous else 0., 1.]
    frame[obs.FIELDS.index('visible_screens')] = .15
    x = (previous['x'][len(frame):] if previous else [0.]*(predict.STATE-len(frame))) + frame
    tables = {k: [] for k in rep.TABLES}

    def add(name, start, labels):
        desc = rep.TABLES[name]
        tables[name].append(rep.row(name, start+[0]*(len(desc.columns)-len(start)), labels))

    add('context', [tick/2, 2], ['', *tags, 'period', 'land'])
    add('history', [0, *frame[:-3], *frame[-2:]], tags)
    for i in choices:
        fields = dict(base=i == 0, full=i in (6, 7), waiting_for_site=i == 6,
                      authorize_bows=i == 6, screens=int(i == 7), authorize_screens=i == 7)
        add('options', [fields.get(k, 0) for k in rep.TABLES['options'].columns], [*actions.ACTIONS[i], *['']*4])
    state = dict(schema=rep.SCHEMA_ID, choices=choices, tables=tables, map=[[0.]*(rep.GRID**2) for _ in rep.CHANNELS])
    return x, state, [i in choices for i in range(len(actions.ACTIONS))]


def _document(job, entries, actors):
    arm = job['subject']
    players = [entries[name] for name in job['actors']]
    spec = dict(mode='match', config=dict(job['case']['game'], strategies=[p['strategy'] for p in players]),
                seed=job['seed'], reverse=job['reverse'], interval=3, rules={}, book=SETTINGS['book'])
    body = dict(version=identity.VERSION, action_schema=actions.ACTIONS_ID, observation=obs.SCHEMA,
                structured=rep.SCHEMA_ID, engine=c.schema.V4.build, specification=json.dumps(spec),
                source='diagnostic', period=15, family=job['family'], salt=job['salt'],
                players={str(i): p['controller'] for i, p in enumerate(players, 1)})
    match = identity.match(body)
    tape, decisions, execution, jobs, prior = [], [], [], [], {}
    stop = 34 if arm == 'warm' else 36
    for tick in range(0, stop, 6):
        pending = []
        for seat in (1, 2):
            if tick % 30 == 0:
                choices = [0, 6, 7] if tick == 0 else [0]
                x, state, mask = _seat(tick, prior.get(seat), choices)
                model = actors.get(arm) if seat == 1 else None
                output = model.infer(x, mask, state=state) if model else None
                index = predict.policy_choice(output, mask) if model else 0
                link = digest([match, seat, tick, tick//30])
                action = dict(suggested=index, action=index, selected=list(actions.ACTIONS[index]), mask=mask,
                              blocked={str(i): 'unavailable' for i, ok in enumerate(mask) if not ok},
                              waiting=index == 6, mandate='archer_full' if index == 6 else 'delegate',
                              permission='accepted')
            else:
                last = prior[seat]
                link = last['id'] if last['mandate'] != 'delegate' else None
                action = dict(suggested=None, mask=[], blocked={}, action=last['action'] if link else None,
                              permission='period' if link else 'delegate', waiting=False)
            issued, receipts, ids = [], [], []
            if seat == 1 and tick in (0, 6):
                item = 'fletching' if tick == 0 else 'archer' if link else 'skirmisher'
                verb = 'research' if tick == 0 else 'train'
                issued.append(dict(verb=verb, actor=10, item=item))
                receipts.append(dict(verb=verb, actor=10, accepted=True, reason=None))
                ids.append(len(jobs))
                jobs.append(dict(id=len(jobs), **issued[0], decision=link, order=0, tick=tick, owner=seat,
                                 accepted=True, reason=None, paid=tick, cost=[0, 0, 10, 0] if not tick else [25, 35, 0, 0]))
            execution.append(dict(tick=tick, seat=seat, issued=issued, receipts=receipts, jobs=ids,
                                  decision=link, **action))
            if tick % 30 == 0:
                prior[seat] = dict(**action, id=link, tick=tick, counter=tick//30, hz=2, seat=seat, x=x,
                                   state=state, issued=issued, match=match, source='diagnostic', seed=job['seed'],
                                   split=job['split'], family=job['family'], forced=False, probability=1.,
                                   behavior=model.sha256 if model else players[seat-1]['controller']['kind'],
                                   outputs=output, expert=0)
                pending.append(prior[seat])
        decisions.extend(pending)
        tape.append(dict(ticks=min(6, stop-tick), forced={}, frame=digest(tick), decisions=digest(pending)))
    body.update(tape=tape, branch=match, execution=digest([execution, jobs]), session=digest([match, stop]), memory={})
    doc = dict(snapshot=sealed(body), execution=execution, decisions=decisions, jobs=jobs, branches=[], probes=[])
    subject = dict(target='loss', changes=int(arm == 'warm'), decisions=2, workers=8, losses=2, military=1,
                   screen_response=response.execution(decisions[::2], jobs, stop=stop),
                   accepted_trace=digest([[j['tick'], dict(actor=10, item=j['item'], verb=j['verb'])] for j in jobs]),
                   paid_trace=digest([[j['paid'], 10, j['item'], j['verb'], j['cost']] for j in jobs]))
    summary = dict(job=job, match=match, pool=c.POOL, engine=body['engine'], hash=body['session'],
                   source='diagnostic', seconds=stop/2, subject=subject, opponent=dict(target='win', decisions=2),
                   winners=[2], ending='conquest', status='win', economy=None, diagnostics={}, probes=[],
                   artifact=digest(dict(pool=c.POOL, job=job, options=SETTINGS)), recording=digest({}),
                   evidence=digest(doc))
    return summary, doc


def _publish(root, plan, entries, actors):
    import torch

    binding = dict(schema='ab.pi-match.binding.v1', **c.FLAGS, plan=digest(plan), actors='accepted-clone-pair',
                   acceptance=c.SEAL, smoke=False, models=c.MODELS, pool=c.POOL, settings=c.OPTIONS,
                   torch=str(torch.__version__), device='cpu', threads=1)
    marker = dict(schema='ab.pi-parallel.binding.v1', **c.FLAGS, diagnostic=binding)
    archive.write(root/'binding.json.gz', marker)
    (root/'stage').mkdir()
    schedule = dict(jobs=plan['jobs'], settings=SETTINGS, pool=c.POOL, entries=entries, engine=plan['engine'])
    rows = []
    for i, job in enumerate(plan['jobs'], 1):
        folder = root/'parents'/str(i)
        archive.write(folder/'pi-match.json.gz', binding)
        archive.write(folder/'schedule.json.gz', schedule)
        summary, doc = _document(job, entries, actors)
        game = folder/'games'/summary['artifact']
        for name, value in [('summary', summary), ('recording', {}), ('evidence', doc)]:
            archive.write(game/(name+'.json.gz'), value)
        row = metrics.measure(summary, doc, c.MODELS.get(job['subject'], 'base'))
        row.update(position=i, summary=digest(summary), snapshot=doc['snapshot']['sha256'],
                   match=summary['match'], evidence=digest(doc))
        replay = dict(summary=digest(summary), snapshot=row['snapshot'], match=row['match'], ending='conquest',
                      frames=6, decisions=4, probes=0, forks=0, branches=False)
        record = dict(binding=digest(binding), replay=replay, row=row)
        receipt = archive.write(folder/'proofs'/f'{i}.json.gz', record)
        archive.write(root/'verified'/f'{i}.json.gz', dict(schema='ab.pi-parallel.position.v1', **c.FLAGS,
                      position=i, job=digest(job), binding=digest(marker), schedule=digest(schedule),
                      receipt=receipt, failures=[]))
        rows.append(dict(row, receipt=receipt, prior_failures=[], replay=replay))
    return archive.write(root/'comparison.json.gz', dict(metrics.compare(plan, rows), binding=binding))


def _models():
    """Two artificial linear preferences for / against a full mandate, all other weights zero."""
    import torch
    from training.loop.rich import Structured

    net = Structured(64, [])
    warm = net.export(c.REFERENCE, phases=['clone'])
    weights = warm['tensors'] = {key: torch.zeros_like(t, dtype=torch.int8).tolist()
                                  for key, t in net.state_dict().items()}
    weights['actor.encode.projections.options.0.weight'][0][2] = 1
    weights['actor.encode.projections.options.2.weight'][0][0] = 1
    weights['actor.compare.0.weight'][0][64] = 1
    weights['actor.compare.2.weight'][0][0] = 1
    cold = deepcopy(warm)
    cold['tensors']['actor.compare.2.weight'][0][0] = -1
    parts = {}
    for role, pin in c.ACCEPTANCE.items():
        allocation = c.ALLOCATIONS['open-study-v1' if role == 'history' else 'open-study-v2']
        origin = dict(role=role, allocation=allocation, engine=c.schema.V4.build,
                      producer=c.PRODUCER, study=c.STUDY, reference=c.REFERENCE)
        parts[role] = dict(acceptance=pin, origin=origin)
    body = dict(schema='ab.continuity.adapt.v2', head='clone', device='cpu', formal_admission=False,
                pretraining=c.PRETRAIN, inputs=parts, adapted=dict(model=warm), target_only=dict(model=cold))
    return body, dict(warm=predict.Frozen(warm), cold=predict.Frozen(cold))


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.job = c.registration()['jobs'][2]
        self.summary, self.doc = _document(self.job, pool.builtin(), {})

    def check(self):
        verified._timeline(self.doc, self.summary, self.job)

    def test_reject_shifted_or_missing_decisions_and_execution(self):
        self.check()
        for field in ('decisions', 'execution', 'jobs'):
            with self.subTest(field=field):
                previous = self.doc[field].pop()
                with self.assertRaises(ValueError):
                    self.check()
                self.doc[field].append(previous)
        self.doc['execution'][2]['tick'] += 1
        with self.assertRaisesRegex(ValueError, 'beat'):
            self.check()

    def test_reject_foreign_partition_even_after_changing_tape(self):
        row = self.doc['decisions'][2]
        for key, value in [('split', 'train'), ('split', 'calibration'), ('split', 'test'), ('seed', 13),
                           ('forced', True), ('source', 'sim'), ('id', 'foreign'), ('counter', 6)]:
            with self.subTest(key=key, value=value):
                original, row[key] = row[key], value
                self.doc['snapshot']['body']['tape'][5]['decisions'] = digest(self.doc['decisions'][2:])
                with self.assertRaises(ValueError):
                    self.check()
                row[key] = original

    def test_missing_state_mask_option_alignment_and_extra_truth(self):
        for error in ('state', 'menu', 'option', 'world', 'history', 'clock', 'blocked'):
            with self.subTest(error=error):
                row = deepcopy(self.doc['decisions'][0])
                state = row['state']
                if error == 'state':
                    row.pop('state')
                elif error == 'menu':
                    row['mask'][6] = False
                elif error == 'option':
                    state['tables']['options'].reverse()
                elif error == 'world':
                    state['world'] = {'hidden': 9}
                elif error == 'history':
                    row['x'][0] = .2
                elif error == 'clock':
                    state['tables']['context'][0][0][0] = .5
                else:
                    row['blocked'] = {}
                with self.assertRaises((ValueError, KeyError)):
                    verified._menu(row, None)

    def test_wrong_receipt_and_mandate(self):
        self.doc['jobs'][0]['order'] = 42
        with self.assertRaisesRegex(ValueError, 'production'):
            self.check()
        self.doc['jobs'][0]['order'] = 0
        self.doc['execution'][2]['decision'] = self.doc['decisions'][0]['id']
        with self.assertRaisesRegex(ValueError, 'mandate'):
            self.check()

    def test_cross_menu_blockage_is_not_a_same_state_disagreement(self):
        opening = dict(view='common', tick=0, legal=[0], blocked={}, waiting=False, actual=0,
                       now=(), intent=(), warm={}, cold={}, tv=0.)
        a = dict(opening, view='a', tick=30, legal=[0, 6], actual=6)
        b = dict(opening, view='b', tick=30, blocked={'6': 'equivalent:0'})
        event = dict(hz=2, visible={30: {}}, paid=[], accepted={}, debits={})
        result = diagnose._contrast(dict(event, stop=34, points=[opening, a]),
                                    dict(event, stop=70, points=[opening, b, dict(b, tick=60)], debits={60: ['x']}))
        self.assertEqual(result['identical_inputs'], 1)
        self.assertEqual(result['different_legal_sets'], 1)
        self.assertEqual(result['left_choice_blocked_on_right'], {'equivalent:0': 1})
        self.assertFalse(result['first_advice']['same_input'])
        self.assertIsNone(result['first_difference_tick']['debits'])

    def test_paid_switches_respect_upgrades_and_simultaneous_debits(self):
        lines = [dict(verb='train', item=item, paid=tick) for tick, item in
                 [(0, 'archer'), (3, 'crossbowman'), (6, 'skirmisher'), (6, 'scout'), (12, 'light_cavalry')]]
        self.assertEqual(diagnose._paid_switches(lines), {'bows>scouts+screens': 1, 'scouts+screens>scouts': 1})

    def test_reject_changed_production_or_clock(self):
        self.doc['jobs'][0]['cost'] = [-1, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, 'production'):
            self.check()
        self.doc['jobs'][0]['cost'] = [0, 0, 0, 0]
        self.check()
        self.summary['seconds'] = 5400.5
        with self.assertRaisesRegex(ValueError, 'duration'):
            self.check()

    def test_real_cli_refuses_self_seal_before_loading_a_model(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive.write(root/'comparison.json.gz', {'games': []})
            run = subprocess.run([sys.executable, '-B', '-m', 'pi_audit', '--out', directory,
                                  '--result', str(root/'absent')], capture_output=True, check=False)
            self.assertEqual((run.returncode, run.stdout), (3, b''))
            self.assertEqual(json.loads(run.stderr), dict(status='BLOCKED', reason='artifact digest mismatch'))
            self.assertEqual([p.name for p in root.iterdir()], ['comparison.json.gz'])


@unittest.skipUnless(find_spec('torch'), 'CPU Torch required for untrained actor fixtures')
class PublishedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        before = torch.get_num_threads()
        stack.callback(torch.set_num_threads, before)
        torch.set_num_threads(1)
        cls.root = Path(stack.enter_context(TemporaryDirectory()))/'published'
        cls.path = cls.root.parent/'artificial.json'
        model, cls.actors = _models()
        raw = encode(sealed(model))
        cls.path.write_bytes(raw)
        models = {k: actor.sha256 for k, actor in cls.actors.items()}
        entries = pool.builtin()
        entries.update({k: pool.entry('learned', 'checkpoint', scope='period', sha256=v) for k, v in models.items()})
        pool_id = digest(dict(entries=entries, engine=c.schema.V4.build, receipts={}))
        # Replace only the independent trust anchors inside this test process. All file I/O,
        # acceptance, inference, replay receipt validation and CLI reporting run as shipped.
        profile = {k: digest(SETTINGS[k]) for k in ('rules', 'book')}
        target = dict(c.target(), profile=profile)
        stack.enter_context(patch.object(c, 'target', return_value=target))
        stack.enter_context(patch.multiple(c, MODELS=models, SIZE=len(raw), FILE=sha256(raw).hexdigest(),
                                           SEAL=digest(model), POOL=pool_id, OPTIONS=digest(SETTINGS)))
        cls.plan = c.registration()
        comparison = _publish(cls.root, cls.plan, entries, cls.actors)
        stack.enter_context(patch.multiple(verified, PLAN=digest(cls.plan), COMPARISON=comparison))
        cls.publication = verified.publication(cls.root)

    def test_positive_cli_same_menu_and_actual_payments(self):
        def inventory():
            return {p: (p.stat().st_mtime_ns, sha256(p.read_bytes()).digest())
                    for p in self.root.parent.rglob('*') if p.is_file()}

        files = inventory()
        out = io.BytesIO()
        with redirect_stdout(io.TextIOWrapper(out, encoding='utf8')) as stdout:
            self.assertEqual(cli.main(['--out', str(self.root), '--result', str(self.path)]), 0)
            report = unseal(json.loads(stdout.buffer.getvalue()))
        self.assertEqual(files, inventory())
        self.assertEqual((len(report['groups']), report['parents'], report['played'], report['replayed']), (4, 12, 0, 0))
        self.assertTrue(all(report[k] is False for k in c.FLAGS))
        self.assertIsNone(report['pre_mask_disagreement'])
        group = report['groups'][0]
        warm = group['arms']['warm']
        for arm in group['arms'].values():
            same = arm['same_menu']
            self.assertEqual(same['singleton'], 1)
            self.assertEqual(same['multi']['top1_different'], 1)
            self.assertEqual(same['first_disagreement']['warm']['top1'], 6)
            self.assertEqual(same['first_disagreement']['cold']['top1'], 0)
            self.assertEqual(same['multi']['warm']['ties'], 1)
            self.assertLess(same['multi']['warm']['mean_confidence'], 1.)
            self.assertGreater(same['multi']['cold']['min_margin'], 0.)
            self.assertEqual(same['screen_switch_now']['n'], 0)
            self.assertEqual(same['screen_switch_including_wait']['n'], 1)
        self.assertEqual(group['learned_inputs']['top1_different'], 1)
        self.assertEqual(group['base_only_inputs']['n'], 0)
        self.assertEqual(group['learned_inputs']['n'], group['distinct_inputs'])
        self.assertEqual(warm['actual']['waiting_with_later_linked_line_debit'], 1)
        self.assertEqual(warm['actual']['train_research_cost'], [25, 35, 10, 0])
        diff = group['comparisons']['warm-base']
        self.assertEqual((diff['seconds_delta'], diff['common_end_tick']), (-1., 34))
        self.assertEqual(diff['first_difference_tick'], dict(view=30, legal=None, actual=0, waiting=0,
                                                            accepted=6, debits=6))
        self.assertTrue(diff['first_advice']['same_input'])
        self.assertEqual(diff['first_debits'][1]['items'], {'train/skirmisher': 1})
        self.assertEqual(diff['common_spend'][0]['items'], {'train/archer': 1, 'research/fletching': 1})
        self.assertEqual(digest(report), digest(diagnose.audit(self.root, self.publication, self.actors)))

    def test_actor_output_and_identity_must_match(self):
        job = self.plan['jobs'][0]
        _, doc = _document(job, archive.read(self.root/'parents/1/schedule.json.gz')['entries'], self.actors)
        row = doc['decisions'][0]
        original = diagnose._point(row, 'warm', self.actors, {})
        row.update(expert=7, hidden_referee_label='arbitrary')
        self.assertEqual(diagnose._point(row, 'warm', self.actors, {}), original)
        row['outputs']['pi'][0] += .000001
        with self.assertRaisesRegex(ValueError, 'reproduced'):
            diagnose._point(row, 'warm', self.actors, {})
        with self.assertRaisesRegex(ValueError, 'unapproved'):
            diagnose.audit(self.root, self.publication, dict.fromkeys(c.MODELS, self.actors['warm']))

    def test_copied_verified_pin_or_wrong_receipt(self):
        for path, source in [('verified/1.json.gz', 'verified/2.json.gz'),
                             ('parents/1/proofs/1.json.gz', 'parents/2/proofs/2.json.gz'),
                             ('parents/1/schedule.json.gz', 'binding.json.gz')]:
            target = self.root/path
            old = target.read_bytes()
            try:
                target.write_bytes((self.root/source).read_bytes())
                with self.assertRaises(ValueError):
                    diagnose.audit(self.root, self.publication, self.actors)
            finally:
                target.write_bytes(old)

    def test_late_parent_self_reseal_or_link_cannot_replace_pinned_evidence(self):
        root, i = self.root, 12
        row = self.publication[1]['games'][i-1]
        file = next((root/'parents'/str(i)/'games').glob('*/evidence.json.gz'))
        before = file.read_bytes()
        try:
            changed = archive.read(file)
            changed['decisions'][-2]['split'] = 'train'
            file.write_bytes(gzip.compress(encode(sealed(changed))))
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                verified.parent(root, self.plan, self.publication[2], row)
        finally:
            file.write_bytes(before)
        twin = root.parent/'linked-evidence'
        twin.hardlink_to(file)
        try:
            with self.assertRaisesRegex(ValueError, 'linked'):
                verified.parent(root, self.plan, self.publication[2], row)
        finally:
            twin.unlink()

    def test_native_actor_parity_on_nonconstant_features_without_other_heads(self):
        from training.loop.rich import Structured

        actor = predict.Frozen(Structured(8, [], seed=71).export(c.REFERENCE, phases=['clone']))
        for legal in ([0], [0, 6, 7]):
            x, state, mask = _seat(0, None, legal)
            expected = actor.infer(x, mask, state=state)['pi']
            with ExitStack() as stack:
                for head in (actor.net.reference, actor.net.intervention):
                    stack.enter_context(head.register_forward_pre_hook(lambda *_: self.fail('ran a V/Q head')))
                actual, scores = diagnose._policy(actor, state, mask)
            self.assertEqual(actual, expected)
            self.assertIn(scores['top1'], legal)
            self.assertEqual(scores['margin'] is None, len(legal) == 1)
            self.assertTrue(all(p == 0 for p, valid in zip(actual, mask) if not valid))

    def test_wrong_adaptation_and_missing_final_slot(self):
        wrong = self.path.with_name('wrong.json')
        wrong.write_bytes(b' ' * c.SIZE)
        with self.assertRaisesRegex(ValueError, 'wrong adaptation JSON'):
            cli.execute(self.root, str(wrong))
        with patch.object(verified, 'COMPARISON', '0'*64), self.assertRaisesRegex(ValueError, 'digest mismatch'):
            verified.publication(self.root)
        pin = self.root/'verified/12.json.gz'
        old = pin.read_bytes()
        try:
            pin.unlink()
            with self.assertRaisesRegex(ValueError, 'publication entries'):
                verified.publication(self.root)
        finally:
            pin.write_bytes(old)


if __name__ == '__main__':
    unittest.main()

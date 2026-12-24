"""One real public study crosses the whole software path, from the pinned engine to a reading machine.

loop_joint records games on the external engine in its own process. This file never imports that
engine. It checks the engine's replay evidence against what BOT recorded, then hands the data and
three synthetic checkpoints between two folders. Nothing is fitted and nothing here is a strength
result: the study is four staged openings per partition.
"""
from dataclasses import replace
from importlib.util import find_spec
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

import test_loop_handoff as base
import test_loop_policy_diagnosis as diagnosis
from training.loop import archive, data, evaluation, games, league, policy_baseline, shards, transfer
from training.loop import sim_evidence as bridge
from training.loop.experiment import Experiment
from training.loop.observation import FIELDS
from training.loop.protocol import OUTCOMES, digest
from training.loop.splits import partition

ENGINE = os.environ.get('AOE2_SIM_EVIDENCE_ROOT')
handoff, tree = base.handoff, base.tree
BOOT = ("import sys; from pathlib import Path; engine, bot, out = sys.argv[1:]; "
        "sys.path[:0] = [engine, bot]; sys.path.append(bot+'/tests'); "
        "import loop_joint; loop_joint.record(Path(out))")


def checkpoint(ds, settings):
    """What a finished fit leaves behind, with the untouched starting weights. No update is made."""
    import torch
    from training.loop import learner
    from training.loop.rich import Structured
    task = ds['task']
    counts = learner.prepare(ds, settings)
    start = learner._fresh_start(ds, settings, ds['rows'], Structured)
    updates = -(-len(ds['rows'])//settings.batch)
    moments = [dict(step=float(updates), exp_avg=torch.zeros_like(p).tolist(),
                    exp_avg_sq=torch.zeros_like(p).tolist())
               for p in learner._parts(Structured.restore(start), task)]
    return dict(plan=learner.protocol(ds, settings, None), counts=counts, epoch=1, updates=updates,
                curve=[dict(epoch=1, updates=updates, loss=0., grad_norm_max=0., decision_kl=None)],
                model=dict(start, phases=[task]), optimizer=moments, finished=True, kl_stop=False)


@unittest.skipUnless(ENGINE and find_spec('torch'), 'needs the pinned public AOE2_sim checkout and CPU torch')
class JointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name).resolve()
        cls.engine = bridge._engine(Path(ENGINE).resolve())
        done = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', BOOT, str(cls.engine),
                               str(bridge.PROJECT), str(cls.root)], cwd=cls.engine,
                              capture_output=True, text=True, timeout=1200)
        if done.returncode:
            raise RuntimeError(done.stderr)
        cls.facts = json.loads((cls.root/'facts.json').read_text(encoding='utf8'))
        cls.home = cls.root/'rl-loop'/cls.facts['study']
        cls.frozen = archive.read(cls.home/'protocol.json.gz')
        cls.salt = cls.frozen['plan']['salt']

    def review(self, items, *, fork=False):
        result = bridge.review(self.engine, dict(schema=bridge.REQUEST, salt=self.salt, fork=fork, items=items))
        report = result.report
        self.assertEqual((report['training_eligible'], report['legal_menu'], report['labels_generated'],
                          report['dataset_generated']), (False, None, False, False))
        self.assertTrue(report['replay_verified'], report.get('reason'))
        self.assertEqual(len(result.frames), len(items) if report['status'] == 'MATCH' else 0)
        return result

    def experiment(self, base):
        """The real Experiment over one folder. Its study is read from disk, never rebuilt here."""
        f = self.frozen
        plan = f['plan']
        pool = SimpleNamespace(identity=f['pool'], engine=f['engine'], entries=f['entries'], hosts={})

        def jobs(split):
            return list(games.schedule(plan['cases'], f['openings'][split], [plan['teach']], plan['known'],
                                       salt=self.salt, split=split, stage='reference'))
        return Experiment(SimpleNamespace(
            config=plan, frozen=f, id=digest(f), reference=f['reference'], engine=f['engine'], seeds=f['openings'],
            limits=league.Limits(**plan['gate']), pool=lambda: pool, reference_jobs=jobs,
            population=lambda split: dict(split=split)), base)

    def test_engine_evidence_agrees_with_every_recorded_game(self):
        """Replay, both sides of a win or loss, payments, partitions and the encoded seat View."""
        self.assertEqual(self.facts['engine'], bridge.ENGINE_KERNEL)
        records = self.facts['games']
        decisions = {}
        for split in ('train', 'dev'):
            root = self.home/'reference'/split
            for s in archive.read(root/'results.json.gz'):
                decisions[s['match']] = archive.read(root/'games'/s['artifact']/'evidence.json.gz')['decisions']
        for tick in (0, 30):
            result = self.review([dict(g['item'], tick=tick) for g in records])
            report = result.report
            self.assertEqual((report['status'], report['group_refusals']), ('MATCH', []))
            self.assertEqual((report['bot_grouping']['families'], report['bot_grouping']['matches']), (8, 32))
            for g, item, frame in zip(records, report['items'], result.frames, strict=True):
                with self.subTest(game=g['name'], tick=tick):
                    seat, end = g['item']['seat'], item['referee_audit']['terminal']
                    self.assertEqual(item['identity']['match'], g['hash'])
                    self.assertEqual(partition(g['item']['family'], self.salt), g['split'])
                    self.assertTrue(item['reconciliation'])
                    # BOT's label follows from a decided ending only.
                    self.assertEqual(end['decided'], g['target'] != 'unresolved')
                    self.assertEqual(g['target'], 'unresolved' if not end['decided'] else
                                     'win' if seat in end['winners'] else 'loss')
                    self.assertEqual([[tick, seat, 'archer', p['cost']] for p in
                                      item['referee_audit']['selected']['payments'] if p['status'] == 'paid'],
                                     [d for d in g['debits'] if d[0] == tick])
                    # The learner saw exactly this View. Only its own last action is added later on.
                    row, = (r for r in decisions[g['match']] if (r['tick'], r['seat']) == (tick, seat))
                    own = {FIELDS.index(k) for k in ('previous_action', 'elapsed')} if tick else set()
                    self.assertEqual([(a, b) for i, (a, b) in enumerate(zip(
                        row['x'][-len(FIELDS):], frame, strict=True)) if a != b and i not in own], [])
        kinds = {(g['kind'], g['target']) for g in records}
        self.assertEqual(kinds, {('win', 'win'), ('loss', 'loss'), ('race', 'win'), ('clock', 'unresolved')})
        self.assertEqual({(g['case'], g['item']['seat'], g['reverse']) for g in records},
                         {('first', 1, r) for r in (False, True)} | {('second', 2, r) for r in (False, True)})

    def test_sibling_facts_and_labels(self):
        """Engine and BOT agree on payments and endings. Undecided or equal branches prove nothing."""
        q = shards.open_index(self.home/'reference'/'train'/'datasets'/'q')
        labelled = {r['decision'] for r in q['rows']}
        self.assertEqual({r['target'] for r in q['rows']}, {'win', 'loss'})
        self.assertTrue(labelled)
        audits = {(a['tick'], t['final']): a for a in q['audits'] for t in a['attempts']}
        statuses, repeated = set(), set()
        for group in self.facts['forks']:
            siblings, kind = group['siblings'], group['kind']
            tick = siblings[0]['tick']
            with self.subTest(game=group['game'], tick=tick):
                report = self.review([s['item'] for s in siblings], fork=True).report
                fork = report['fork']
                finals = {s['final'] for s in siblings}
                self.assertEqual('match_duplicate' in report['group_refusals'], len(finals) < len(siblings))
                audit = audits[tick, siblings[0]['final']]
                verdict = audit['comparison']
                rows = [r['action'] for r in q['rows'] if r['start'] == audit['start']]
                self.assertCountEqual(rows, verdict['actions'])
                if len(finals) == 1:
                    # Every busy-line choice sent the same orders, so this is one game told three times.
                    # The engine offers no comparison and BOT makes no label from it.
                    self.assertEqual((report['status'], fork['seat']), ('REFUSED', None))
                    self.assertFalse(any(s['debits'] for s in siblings))
                    self.assertEqual((verdict['status'], rows),
                                     ('undecided' if kind == 'clock' else 'refused', []))
                    repeated.add((siblings[0]['item']['seat'], tick, kind))
                    continue
                self.assertEqual((fork['seat'], fork['tick']), (siblings[0]['item']['seat'], tick))
                self.assertEqual([b['terminal']['decided'] for b in fork['branches']],
                                 [s['target'] != 'unresolved' for s in siblings])
                for s, b in zip(siblings, fork['branches'], strict=True):
                    paid = [p for p in b['payments'] if p['status'] == 'paid']
                    self.assertEqual([p['cost'] for p in paid], [d[3] for d in s['debits']])
                    self.assertEqual(b['match'], s['final'])
                    # Every order behind a legal menu entry was accepted by the engine.
                    self.assertEqual((s['execution']['rejected'], s['execution']['complete']), (0, True))
                self.assertEqual(audit['censored'], kind == 'clock')
                self.assertEqual('fork_undecided' in report['group_refusals'], kind == 'clock')
                equal = len({json.dumps(s['debits']) for s in siblings}) < len(siblings)
                self.assertEqual('fork_no_executed_difference' in report['group_refusals'], equal)
                # An unpaid control and one real payment, with the same commands afterwards.
                pair = [next((s for s in siblings if s['action'] == 0), None),
                        next((s for s in siblings if s['debits']), None)]
                if tick and None not in pair:
                    pair = self.review([s['item'] for s in pair], fork=True).report
                    statuses.add((kind, pair['status']))
        self.assertEqual({(seat, tick) for seat, tick, _ in repeated}, {(1, 30), (2, 30)})
        self.assertIn(('win', 'MATCH'), statuses)
        self.assertNotIn(('clock', 'MATCH'), statuses)
        # In the race the first payment decides, and BOT learns that from both seats.
        race = [g for g in self.facts['forks'] if g['kind'] == 'race' and g['siblings'][0]['tick'] == 0]
        self.assertEqual({g['siblings'][0]['item']['seat'] for g in race}, {1, 2})
        for g in race:
            self.assertEqual({bool(s['debits']) for s in g['siblings'] if s['target'] == 'win'}, {True})
            self.assertIn((0, 'loss'), {(s['action'], s['target']) for s in g['siblings']})
        clock = {t['final'] for g in self.facts['forks'] if g['kind'] == 'clock' for t in g['siblings']}
        self.assertTrue(clock and clock.isdisjoint(r['final'] for r in q['rows']))

    def test_mixed_or_foreign_evidence_is_refused(self):
        first, other = (next(g for g in self.facts['games'] if g['kind'] == k)['item'] for k in ('win', 'loss'))
        cases = {
            'MISMATCH': [dict(first, evidence=other['evidence'])],
            'REFUSED': [dict(first, tick=0), dict(first, tick=0)],
            'INVALID': [dict(first, tick=1)],
        }
        for status, items in cases.items():
            with self.subTest(status):
                result = bridge.review(self.engine, dict(
                    schema=bridge.REQUEST, salt=self.salt, fork=False,
                    items=[dict(i, tick=i.get('tick', 0)) for i in items]))
                self.assertEqual((result.report['status'], result.frames), (status, ()))

    def test_three_heads_travel_and_are_read_without_a_fit(self):
        """heads-in, synthetic checkpoints through the real stages, heads-out, read-only evaluation."""
        import torch
        from training.loop.learner import Fit, InsufficientSupport, prepare
        local = self.root/'local'/'rl-loop'
        shutil.copytree(self.root/'rl-loop', local)
        self.addCleanup(shutil.rmtree, self.root/'local')
        self.addCleanup(shutil.rmtree, self.root/'colab')
        home, remote = local/self.home.name, self.root/'colab'/'rl-loop'/self.home.name
        versions = dict(bot='a'*40, sim=bridge.ENGINE_REVISION, torch=torch.__version__)
        sent = handoff.export(home, self.root/'local'/'in.tar', kind='heads-in', heads=handoff.HEADS,
                              versions=versions)
        transfer.restore(self.root/'local'/'in.tar', remote.parent, records=True,
                         expected=sent['manifest_sha256'])
        ex = self.experiment(remote.parent)
        for task in handoff.HEADS:
            ds = ex._dataset('train', task)
            state = checkpoint(ds, ex._settings(task))
            for name in ('epoch-000001', 'final'):
                archive.write(remote/'heads'/task/f'{name}.json.gz', state)
            if task == 'value':  # a flat prior and an unchanged temperature, chosen by nobody's data
                held = ex._dataset('calibration', task)
                archive.write(remote/'heads'/task/'baselines.json.gz', dict(
                    schema='ab.loop.baseline.v1', train=shards.dataset_id(ds), prior=[.25]*len(OUTCOMES),
                    features=list(evaluation.LINEAR), linear=[[0.]*len(OUTCOMES)]*(1+len(evaluation.LINEAR)),
                    **{k: ds[k] for k in ('reference', 'engine', 'salt')}))
                archive.write(remote/'heads'/task/'calibration.json.gz', dict(
                    original=digest(state['model']), set=shards.dataset_id(held), temperature=1.))
        with patch('torch.optim.AdamW', side_effect=AssertionError('optimizer')), \
                patch('torch.optim.LBFGS', side_effect=AssertionError('optimizer')):
            keys = ex.fit_heads(parallel=1)
        self.assertIn('imitation', keys)
        back = handoff.export(remote, self.root/'colab'/'out.tar', kind='heads-out', heads=handoff.HEADS,
                              versions=versions)

        before = tree(home)
        report = handoff.import_heads(self.root/'colab'/'out.tar', home, expected=back['manifest_sha256'],
                                      versions=versions)
        self.assertEqual(report['reused'], [])
        after = tree(home)
        self.assertEqual({k: v for k, v in after.items() if k in before}, before)
        self.assertEqual(tree(home/'heads'), tree(remote/'heads'))

        here = self.experiment(local)
        clone, merged = (archive.read(home/n) for n in ('heads/clone/model.json.gz', 'imitation.json.gz'))
        with patch('torch.optim.AdamW', side_effect=AssertionError('optimizer')), \
                patch.object(policy_baseline, 'learn', side_effect=AssertionError('refit')), \
                patch('training.loop.experiment.write', side_effect=AssertionError('write')):
            sets = {k: here._dataset('dev', k) for k in handoff.HEADS}
            data.compatible(*sets.values(), *(here._dataset('train', k) for k in handoff.HEADS))
            controls = here._published_policy_controls(sets['clone'])
            joint = archive.read(home/'heads'/'assessment.json.gz')
            self.assertEqual(evaluation.policy_report(merged, sets['clone'], controls=controls), joint['clone'])
            self.assertEqual(evaluation.q_report(merged, sets['q'], draws=here.study.limits.draws), joint['q'])
            prior = archive.read(home/'heads'/'value'/'baselines.json.gz')
            value = here._value_report(merged, sets['value'], prior)
            self.assertEqual({k: v for k, v in value.items() if k != 'strata'},
                             {k: v for k, v in joint['value'].items() if k != 'strata'})
        # The local archive also names the opponents, which stayed out of the bundle.
        report = diagnosis.tool.diagnose(home, model=True)
        self.assertEqual(report['model']['sha256'], digest(clone))
        self.assertEqual(report['attribution']['dev']['unknown_decisions'], 0)
        self.assertEqual(tree(home), after)

        # One contrasting opening is enough for this fixture alone. Two are already refused.
        with self.assertRaisesRegex(InsufficientSupport, 'different branch outcomes'):
            prepare(here._dataset('train', 'q'), replace(here._settings('q'), min_families=2))

        # What this fixture cannot give: the formal study's support and a qualified teacher.
        formal = json.loads((bridge.PROJECT/'experiments'/'learning'/'structured-v2.json').read_bytes())['learner']
        for task in handoff.HEADS:
            cfg = {k: v for k, v in formal.items() if k != 'tasks'} | formal['tasks'][task] | dict(device='cpu')
            with self.subTest(task), self.assertRaisesRegex(InsufficientSupport, 'too few independent openings'):
                prepare(here._dataset('train', task), Fit(**cfg))
        with self.assertRaises(FileNotFoundError):
            here._qualified()


if __name__ == '__main__':
    unittest.main()

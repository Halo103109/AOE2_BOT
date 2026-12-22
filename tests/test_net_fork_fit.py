import copy
import tempfile
import unittest
from pathlib import Path

from tools import net_fork_job as job, net_fork_report as audit, net_fork_pace as pace
from training import net_fork_panel as panel


def row(seed, tick, gain, *, split='valid', turn=False, mode='1v1'):
    raw = [4, 0, 1, 2, 0, 0, 200, 35, 100, 6, 1, 950]
    return dict(split=split, group=str(seed), tick=tick, comparable=True, gain=gain,
                rule=turn, net=turn, x=[0]*12, raw=raw, budget=[200, 35, 100, 0],
                mode=mode, villagers=0, produced_villagers=0, balance=1.0)


def model(turn):
    return dict(w1=[[0]*12 for _ in range(16)], b1=[0]*16, w2=[[0]*16 for _ in range(4)],
                b2=[0,0,0,int(turn)])


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.r = [row(752000, t, 3.5) for t in range(4)] + [row(752001, 1, -4)]

    def test_group_balance_survives_packing(self):
        val = panel.unpack(panel.compact(self.r, 'valid'), 'valid')
        self.assertEqual(val['weight'].tolist(), [3, 3, 3, 3, 12])
        self.assertEqual(panel.selection(model(False), val), (0, 0, 0))
        self.assertEqual(panel.selection(model(True), val), (12, 24, 24))
        self.assertEqual(audit._valid_key(model(True), self.r), (12, 24, 24))
        ignored = [dict(r, future='hidden', budget=[5]*4) for r in self.r]
        self.assertEqual(panel.compact(self.r, 'valid'), panel.compact(ignored, 'valid'))

    def test_refuses_mixed_test_repeats_or_unmatched_times(self):
        for rows in ([dict(self.r[0], split='test')], [dict(self.r[0], group='753000')],
                     self.r[:1]*2, [dict(self.r[0], comparable=False)],
                     [dict(self.r[0], gain=.25)], [dict(self.r[0], gain=float('nan'))],
                     [dict(self.r[0], x=[16]*12)]):
            with self.assertRaises(ValueError):
                panel.compact(rows, 'valid')
        blob = panel.compact(self.r, 'valid')
        for bad, split in ((blob,'test'), (blob,'train'), (blob[:-1],'valid'), (blob+blob,'valid')):
            with self.assertRaises(ValueError):
                panel.unpack(bad, split)

    def test_notebook_reproducible_no_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'train.bin').write_bytes(panel.compact([row(751000,0,2,split='train')],'train'))
            (root/'valid.bin').write_bytes(panel.compact(self.r,'valid'))
            a, nb = job.notebook(root)
            (root/'test.bin').write_bytes(b'not a model input')
            self.assertEqual((a,nb), job.notebook(root))
            self.assertEqual(len(nb['cells']), 6)
            self.assertNotIn('test.bin', str(nb))
            self.assertEqual(nb['metadata']['accelerator'], 'GPU')
            self.assertIn(a, ''.join(nb['cells'][2]['source']))
            (root/'valid.bin').write_bytes(panel.compact(self.r[:-1],'valid'))
            self.assertNotEqual(a,job.notebook(root)[0])

    def test_rejects_candidate_drift(self):
        never, yes = model(False), model(True)
        models = [never] + [yes]*11
        rows = self.r
        keys = [list(audit._valid_key(m,rows)) for m in models]
        entries = [dict(method=m,seed=s,key=keys[i],step=100,flips=0,gain_vs_rule=-keys[i][0]/48)
                   for i,(m,s) in enumerate(audit.TRIALS)]
        report = dict(job='test', id=['ab.fork.fit.v1','test','digest',audit.TRIALS,16,128,800,200.],
                      step=800,candidates=entries,selected=entries[0],
                      history=[dict(step=i,loss=[0.]*12,validation=keys) for i in range(100,801,100)])
        audit.verify_candidates(report,models,never,rows,'test','digest')
        for candidate in (yes, dict(never,b2=[1,0,0,0])):
            with self.assertRaises(ValueError):
                audit.verify_candidates(report,models,candidate,rows,'test','digest')
        invalid = copy.deepcopy(report)
        invalid['history'][0]['validation'][0] = [1,2,3]
        with self.assertRaises(ValueError):
            audit.verify_candidates(invalid,models,never,rows,'test','digest')

    def test_conditional_gain_and_screen(self):
        scores = audit.comparison(self.r, model(True), dict(index=0,cut=0,ge=False))
        self.assertEqual(scores['contrasts']['rule']['mean'], -.25)
        self.assertEqual(scores['contrasts']['always']['mean'], 0)
        self.assertFalse(audit.passes({'1v1':scores}))
        both = dict.fromkeys(['1v1','2v2'],scores)
        self.assertFalse(audit.passes(both))
        for x in scores['contrasts'].values():
            x['ci95'] = [.1, 1.]
        self.assertTrue(audit.passes(both))
        scores['contrasts']['rule']['economy']['villagers']['mean'] = -.01
        self.assertFalse(audit.passes(both))

    def test_secondary_checks_separate_eligibility_from_advice(self):
        def sample(seed, gain, rule):
            parts = dict(own_saved=gain/2, enemy_extra=gain/2, exchange=gain)
            return dict(row(seed, 0, gain, turn=rule), parts=parts)
        rows = [sample(753000, 12, True), sample(753001, 8, False)]
        flip, keep = model(True), model(False)
        diag = audit.diagnostics(rows, flip, [flip, keep, flip])
        self.assertEqual(diag['scope']['restricted']['mean'], 0)
        self.assertEqual(diag['scope']['expansion']['mean'], 4)
        self.assertEqual(diag['losses']['own_saved'], 2)
        self.assertEqual(diag['stability']['split_orders'], 2)
        with self.assertRaises(ValueError):
            audit.diagnostics(rows, keep, [flip]*3)
        rows[-1]['gain'] += 1
        with self.assertRaises(ValueError):
            audit.diagnostics(rows, flip, [flip, keep, flip])

    def test_unobserved_features_must_have_no_weight(self):
        row1 = dict(self.r[0], x=[1]*12)
        row1['x'][1] = 0
        winner = model(True)
        self.assertEqual(audit.neutral_columns([row1], [winner]), [1])
        winner['w1'][3][1] = -5
        with self.assertRaises(ValueError):
            audit.neutral_columns([row1], [model(False), winner])
        row2 = dict(self.r[1], x=[0,1]+[0]*10)
        self.assertEqual(audit.neutral_columns([row1,row2], [winner]), [])

    def test_reference_is_never_a_fork_seed(self):
        study = pace.protocol()
        self.assertEqual(len(study['jobs']), 64)
        self.assertTrue(all(len(j['ticks_ms']) == 2 for j in study['jobs']))
        self.assertFalse({j['game']['seed'] for j in study['jobs']} & set(range(751000,754000)))

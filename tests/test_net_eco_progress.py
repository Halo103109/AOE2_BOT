"""Guard the separation between directional development results and held-out decisions."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from training.economy import batch, progress
from tests.test_net_eco_feedback import matched


def observed(seed, arm, delivered):
    base = dict(villagers=32, trained=30, lost_villagers=1, military=18,
                no_army=0, delivered=delivered, age=2, castle=0,
                idle_need_s=21, idle_tc_s=32, blocked_s=2, feudal_capped_s=651)
    return dict(seed=seed, slot=1, arm=arm, start='layout',
                checkpoints={'1200.0':base, '1500.0':dict(base,delivered=delivered+3000)})


class Progress(TestCase):
    def test_early_or_missing_game_cannot_pass_silently(self):
        rows = [observed(seed, arm, 7200+int(arm=='D')*100)
                for seed in (1,2) for arm in ('C','D')]
        result = progress.paired(rows, ['D-C'])['D-C']
        self.assertEqual(result['20']['delivered']['delta'], 100)
        self.assertEqual(result['audit']['reward_up'], 2)
        self.assertNotIn('gate', result)
        del rows[-1]['checkpoints']['1500.0']
        result = progress.paired(rows, ['D-C'])['D-C']
        self.assertEqual(result['audit']['skipped'][0]['seed'], 2)
        self.assertNotIn('25', result)

    def test_unplanned_review_rejected(self):
        for func in (progress.training, progress.development):
            with self.assertRaises(ValueError):
                func(Path('unused'), 2)

    def test_recomputed_feedback_is_required(self):
        jobs, rows = matched()
        for r in rows:
            r['outcome'] = {'status':'timeout'}
            for frame in r['checkpoints'].values():
                frame['no_army'] = 0
        model = jobs[0]['model']
        key = batch.digest(progress.reinforce.update(jobs, rows))
        smoke = dict(job=key, resume_exact=True, digest='r')
        records = {
            'info.json':dict(job=key, engine={'device':'cpu'}, smoke=smoke, checkpoint='ck'),
            'receipt.json':dict(model='r', files={'checkpoint.pt':'ck'}),
            'result.json':dict(job=key, history=[dict(step=n, approx_kl=0, clip_fraction=0)
                                                for n in range(1,7)]),
            'summary.json':{},
        }
        with (patch.object(progress.reinforce, 'model_at', return_value=model),
              patch.object(progress.reinforce, 'schedule', return_value=jobs),
              patch.object(progress.labels, 'records', return_value=rows),
              patch.object(batch, 'read', side_effect=lambda f: records[f.name])):
            args = (Path('unused'), 'D', 1, model)
            self.assertEqual(progress.checkpoint(*args)[2]['games'], 4)
            rows[0]['checkpoints']['1200.0']['military'] = 0
            with self.assertRaisesRegex(ValueError, 'record'):
                progress.checkpoint(*args)

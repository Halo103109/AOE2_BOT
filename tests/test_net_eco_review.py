"""Directional and incomplete outcomes must not become release claims."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from training.economy import batch, holdout, labels, review


class StudyReview(TestCase):
    def test_predeclared_forecast_criteria(self):
        metrics = {k:dict(delta=0.) for k in ('delivered','military20','no_army20',
            'feudal_capped_s','villagers','idle_need_s','castle')}
        metrics['future'] = dict(lo=.1)
        self.assertEqual(review.reasons(metrics), [])
        for key, limit, step in (('military20',-1.5,-.01),('no_army20',.02,.001),
                                 ('feudal_capped_s',20.,.01),('villagers',-1.,-.01),
                                 ('idle_need_s',15.,.1),('castle',-.1,-.01)):
            self.assertEqual(review.reasons(dict(metrics, **{key:dict(delta=limit)})), [])
            self.assertEqual(review.reasons(dict(metrics, **{key:dict(delta=limit+step)})), [key])
        metrics['future']['lo'] = 0.
        metrics['delivered']['delta'] = -1
        self.assertEqual(len(review.reasons(metrics)), 2)

    def test_incomplete_test_and_transfer_status(self):
        roster = {a:None for a in holdout.ARMS}
        jobs = [dict(arm=a,seed=10,slot=1) for a in roster]
        rows = [dict(j,start='world',outcome=dict(status='timeout'),checkpoints={}) for j in jobs]
        freeze = dict(models={k:batch.digest(v) for k,v in roster.items()},
                      schedules={k:batch.digest(jobs) for k in ('duel','team')})
        def read(path):
            if path.name=='holdout.json':
                return freeze
            if path.name=='report.json':
                return holdout.report(rows)
            return {}
        with (patch.object(holdout,'roster',return_value=roster),
              patch.object(holdout,'schedule',return_value=jobs),
              patch.object(labels,'records',return_value=rows),
              patch.object(batch,'read',side_effect=read)):
            one = review.summarize_test(Path('unused'), 'duel')['results']
            self.assertFalse(one['gate']['eligible'])
            self.assertEqual(one['incomplete_seeds'], [10])
            self.assertNotIn('opponents', one)
            self.assertNotIn('gate', review.summarize_test(Path('unused'), 'team')['results'])
            freeze['models']['D'] = 'unfrozen'
            with self.assertRaises(ValueError):
                review.summarize_test(Path('unused'), 'duel')

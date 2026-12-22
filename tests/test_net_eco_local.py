"""Offline checks for reinforcement fallback and demand replay diagnostics."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import TestCase

from training.economy import batch, cpu_update, demand, reinforce
from tests.test_net_eco_feedback import matched


class LocalChecks(TestCase):
    def test_checkpoint_and_independent_forward_required(self):
        data = reinforce.update(*matched())
        model = deepcopy(data['model'])
        model['b2'][0] = .01
        result = dict(job=batch.digest(data), step=6, models=[model],
                      history=[dict(approx_kl=.003)])
        smoke = dict(job=result['job'], resume_exact=True, digest=batch.digest(result))
        cpu_update.verify(data, smoke, result)
        for change in (dict(resume_exact=False), dict(job='other'), dict(digest='other')):
            with self.assertRaises(ValueError):
                cpu_update.verify(data, dict(smoke, **change), result)
        data['steps'][0][2] += .05
        smoke['job'] = result['job'] = batch.digest(data)
        smoke['digest'] = batch.digest(result)
        with self.assertRaisesRegex(ValueError, 'starting policy'):
            cpu_update.verify(data, smoke, result)

    def test_idle_conditions_use_prior_view_and_pending_population(self):
        archer = NS(producer='range', cost=(0,25,45,0), pop=1)
        types = {'archer':archer}
        def condition(*own, pop=3, wood=25):
            view = NS(own=own, pop=pop, limit=5, stock=(50,wood,45,0))
            return demand.feudal_context(view, archer, types)
        site = NS(kind='range', finished=True, queue=())
        busy = NS(kind='range', finished=True, queue=('archer',))
        self.assertEqual(condition(), 'no_range')
        self.assertEqual(condition(busy), 'busy')
        self.assertEqual(condition(site, busy, pop=4), 'pop')
        self.assertEqual(condition(site, wood=24), 'stock')
        self.assertEqual(condition(site, busy), 'other')

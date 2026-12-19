import unittest

import numpy as np

from training.raid_confirm import SEEDS
from training.raid_eval import SPLITS, WAITS, expected, expected_late, states, summarize


class RaidExpectationTest(unittest.TestCase):
    def test_disjoint_seeds_and_scenarios(self):
        training = [s+i for s in SEEDS for i in (0, 1, 2, 3, 20)]
        self.assertEqual(len(set(training)), len(training))
        self.assertFalse(set(training) & {seed for _, seed, _ in SPLITS})
        self.assertFalse(states(1000, 9)[:, 2:4].prod(axis=1).any())
        self.assertTrue(states(1000, 9, True)[:, 2:4].all())

    def test_delay_integral(self):
        for width in (1, 4, 6, 9):
            for cap in (16, 32):
                delays = expected_late(np.array([-60, cap/2-.85*width, 60]), width, cap)
                np.testing.assert_allclose(delays, [0., cap/2, cap], atol=1e-9)

    def test_independent_simulation(self):
        # Same primitives but draw both Bernoulli shocks explicitly,
        # without the integrated formula or the GPU trainer.
        rng = np.random.default_rng(640)
        x = np.vstack([states(6, 4), states(6, 101, True)])
        t = np.resize(WAITS[::-1], len(x))[:, None]
        eta, road, narrow, engaged, workers, spear, urg, exposed = x.T[:, :, None]
        z = rng.random((4, len(x), 32768))
        delay = (1+5*narrow+3*engaged)*(.35+z[0])
        late = np.clip(t+road+delay-eta-(z[1]-.5)*8, 0, 16)
        blocked = z[2] < .04+.5*narrow*spear
        lost = z[3] < (t/18)*spear*(.25+.3*engaged+.3*blocked)
        utility = workers*(t-.023*t*t)/110 - .9*lost - t*spear*.012 - late*(.035+.07*urg+.06*exposed)
        ref = expected(x)[np.arange(len(x)), t[:, 0]//2]
        diff = abs(utility.mean(axis=1)-ref)
        self.assertTrue(np.all(diff < 6*utility.std(axis=1)/np.sqrt(utility.shape[1])+1e-8))

    def test_sample_interval(self):
        self.assertEqual(summarize(np.ones(4))['ci95'], [1., 1.])

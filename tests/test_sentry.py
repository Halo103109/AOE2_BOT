import unittest
from unittest.mock import patch

import numpy as np

from training.campaign import PERIOD, STEP, STEPS
from training.lines_eval import OLD
from training.lines_stress import TRAINED
from training.sentry import DEFENSE, FREE, MINUTE, Windows, play, pulse, sampled
from training.sentry_eval import gates
from training.waves_eval import MEASURES, THREATS, free_for_all, wave_game


class AlarmTimes(unittest.TestCase):
    def test_all_phases_durations_and_sampling_speeds_against_explicit_clock(self):
        start = np.repeat(np.arange(STEP), 10)
        width = np.tile(np.arange(1, 11), STEP)
        signal = pulse(start, width)
        self.assertEqual(signal.shape, (MINUTE, STEP*10))
        for every in (1, 5):
            for memory in (0, STEP, 2*STEP):
                last = np.full(len(start), -999)
                for sec in range(0, MINUTE, every):
                    last[(start <= sec) & (sec < start+width)] = sec
                    if sec % STEP == 0:
                        expected = sec-last < max(1, memory)
                        np.testing.assert_equal(sampled(signal, sec, memory, every), expected)
        self.assertEqual(sum(sampled(signal, t, 0, 1).sum() for t in (0, 15)), 55)
        self.assertTrue((sampled(signal, 0, 15, 1) | sampled(signal, 15, 15, 1)).all())

    def test_exact_expiry_and_no_anticipation(self):
        clock = Windows(98, 3, 'short')
        clock.onset[0] = [0, 1, 14]
        clock.width[0] = [1, 1, 2]
        self.assertFalse(clock.decide(PERIOD-1, 15).any())
        clock.observe(PERIOD, np.ones(3, bool), 15)
        np.testing.assert_equal(clock.decide(PERIOD, 15), [1, 0, 0])
        np.testing.assert_equal(clock.decide(PERIOD+1, 15), [0, 1, 1])
        self.assertFalse(clock.decide(PERIOD+2, 15).any())
        np.testing.assert_equal(clock.extra, [0, 1, 0])
        np.testing.assert_equal(clock.spurious, 0)
        self.assertRaises(ValueError, clock.observe, STEPS, np.ones(3, bool), 15)

    def test_absent_armies_cannot_signal_and_noise_is_labelled(self):
        for case in ('short', 'sustained', 'sparse'):
            clock = Windows(11, 48, case)
            clock.observe(PERIOD, np.zeros(48, bool), 15)
            self.assertFalse(clock.raw.any())
        clock = Windows(11, 48, 'noise_only')
        clock.observe(PERIOD, np.ones(48, bool), 15)
        for t in range(PERIOD, 2*PERIOD):
            clock.decide(t, 15)
        self.assertTrue(clock.spurious.any())
        np.testing.assert_equal(clock.spurious, clock.used)
        np.testing.assert_equal(clock.detected, 0)

    def test_sustained_shortcut_matches_prior_ffa(self):
        for style in THREATS:
            old = free_for_all(3102, 21, style, 'rush', TRAINED)
            current = play(3102, 21, 'rush', 'sustained', 0, selection=style)
            np.testing.assert_equal(current[:, FREE.index('points')], old[:, 0])
            np.testing.assert_equal(current[:, FREE.index('used')]/STEPS, old[:, 1])

    def test_without_signals_same_defense_outcomes_as_v3(self):
        for seat, mode in enumerate(('together', 'relay', 'mixed')):
            spec = dict(group='short_gold', mode=mode, n=13, seed=326)
            old = wave_game(**spec, seat=seat, rival='trained', weights=OLD)
            with patch.object(Windows, 'observe', return_value=None):
                result = play(**spec, opponent='trained', scenario='short', defender=seat, memory=15)
            for k in ('gap', 'incoming', 'exposed', 'losses', 'points'):
                np.testing.assert_equal(result[:, DEFENSE.index(k)], old[:, MEASURES.index(k)])
            np.testing.assert_equal(result[:, DEFENSE.index('used')], 0)

    def test_false_alarms_block_adoption(self):
        stats = dict(delta={'latch':dict(gap=dict(delta=100, ci95=[50, 150]),
                                         exposed=dict(delta=-.1))})
        defense = {key:dict(overall=stats, modes=dict(relay=stats)) for key in ('short', 'noisy', 'sparse')}
        free = {key:dict(results={'ring':dict(delta={'latch':dict(points_pp=dict(ci95_pp=[-1, 3]))})})
                for key in ('short', 'noisy', 'noise_only')}
        self.assertTrue(gates(defense, free)['passed'])
        free['noise_only']['results']['ring']['delta']['latch']['points_pp']['ci95_pp'][0] = -2.01
        self.assertFalse(gates(defense, free)['passed'])

"""Synthetic allocation checks without any third-party workbook."""
from copy import deepcopy
from unittest import TestCase

from tools.teacher_schedule import Point
from training.apprentice.quota_control import evaluate, inputs, ordered_action
from training.apprentice import quota


def samples():
    return [Point(n, 0, food, n - food, 0, 0, 0)
            for n, food in ((5, 4), (6, 5), (6, 3), (7, 4), (9, 5))]


class TestControl(TestCase):
    def test_split_same_population_and_free_run(self):
        data = samples()
        before = deepcopy(data)
        report, saved = evaluate(data)
        self.assertEqual(data, before)
        self.assertEqual((report["groups"], report["points"], report["rows"]), (4, 5, 33))
        folds = saved["folds"]
        self.assertEqual([k["held_points"] for k in folds], [1, 2, 1, 1])
        for fold in folds:
            self.assertEqual(fold["fit_groups"], 3)
            n = int(fold["group"].split("-v")[1])
            for result in fold["results"].values():
                self.assertEqual(sum(result["counts"].values()), n)
                self.assertEqual(len(result["predictions"]), n * fold["held_points"])
        self.assertEqual((report["better"] + report["tied"] + report["worse"]), 4)

    def test_change_held_counts_does_not_change_fitted_models_or_rollouts(self):
        data = samples()
        alt = data[:-1] + [Point(9, 0, 6, 2, 1, 0, 0)]
        pairs = [evaluate(points)[1]["folds"][-1] for points in (data, alt)]
        self.assertEqual(pairs[0]["models"], pairs[1]["models"])
        for method in ("tree", "prior"):
            self.assertEqual(*(fold["results"][method]["counts"] for fold in pairs))

    def test_invalid_group_or_duplicate_source(self):
        self.assertRaises(ValueError, evaluate, samples()[1:3])
        self.assertRaises(ValueError, evaluate, samples() * 2)
        with self.assertRaises(ValueError):
            ordered_action((1, 0, 0, 0), inputs(quota.features(quota.initial(1, 1))), ["wood"])

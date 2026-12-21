import unittest
from unittest.mock import patch

from training.apprentice import focus


class ValidationOnly(unittest.TestCase):
    def test_final_and_teachers_excluded(self):
        for data in [dict(split="final"), dict(split="validation", policy="rule"),
                     dict(split="validation", policy="student", teacher_disconnected=False)]:
            with self.assertRaisesRegex(ValueError, "validation"):
                focus.classify(data)

    def test_one_pair_counts_once_and_requires_agreement(self):
        prefix = ("siege", "g1", 132, 3, "student")
        pair = {(*prefix, mirror): {} for mirror in (False, True)}
        a = dict(bucket="assault_no_fire", assault_orders=1, intercept_steps=0, withdraw_after_assault=0)
        with patch.object(focus, "classify", return_value=a):
            out = focus.audit(pair)
            self.assertEqual(out["totals"]["siege"]["episodes"], 1)
            self.assertEqual(out["buckets"]["siege"]["assault_no_fire"], 1)
        with patch.object(focus, "classify", side_effect=[a, dict(a, assault_orders=2)]):
            with self.assertRaisesRegex(ValueError, "mirror"):
                focus.audit(pair)

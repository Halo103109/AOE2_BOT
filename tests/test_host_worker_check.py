"""The zero-weight and field changes must remain separate, including regressions."""
from copy import deepcopy
import json
from unittest import TestCase

from tools import host_worker_check as compare


class WorkerChecks(TestCase):
    def setUp(self):
        self.result = json.loads(compare.RECEIPT.read_bytes())

    def test_keep_all_three_outcomes_against_the_same_scripts(self):
        compare.check(self.result)
        ref = json.loads(compare.history.RECEIPT.read_bytes())["samples"][compare.CASE]
        self.assertEqual(self.result["scripts"], {k: t["script"] for k, t in ref["seats"].items()})
        rows = self.result["windows"]
        self.assertEqual([r["seats"]["1"]["outside"] for r in rows], [5265, 2294, 4076])
        self.assertEqual([r["seats"]["1"]["last"]["idle"] for r in rows], [40, 26, 26])
        self.assertEqual(rows[2]["first_changed_sample_tick"], {"1": 2400, "2": 1200})
        for r in rows:
            self.assertGreater(r["seats"]["2"]["accepted"]["idle"], 0)
            self.assertEqual(r["seats"]["1"]["sheltered"], 0)

    def test_not_a_ranking_and_not_a_repeat(self):
        for key in ("training_eligible", "unfinished"):
            with self.assertRaises(ValueError):
                compare.check(dict(self.result, **{key: not self.result[key]}))
        data = deepcopy(self.result)
        data["windows"][2]["session"] = data["windows"][0]["session"]
        with self.assertRaisesRegex(ValueError, "comparison"):
            compare.check(data)
        for k, value in (("workers", 52), ("outside", -1), ("total", 0)):
            data = deepcopy(self.result)
            data["windows"][0]["seats"]["1"][k] = value
            with self.assertRaisesRegex(ValueError, "counts"):
                compare.check(data)
        data = deepcopy(self.result)
        data["windows"][0]["seats"]["1"]["accepted"]["helper/idle"] = 0
        with self.assertRaisesRegex(ValueError, "baseline"):
            compare.check(data)

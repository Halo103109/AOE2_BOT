"""Check the published timing design and summaries without loading any library."""
from collections import Counter
import json
import math
from statistics import median
import unittest

from sim.rules import digest
from tools import sim_paired_timing as bench


class TeamTiming(unittest.TestCase):
    def test_order_balance(self):
        # One observation per position, per treatment and per ordered transition.
        for order in (*bench.ORDERS, *zip(*bench.ORDERS, strict=True)):
            self.assertCountEqual(order, range(4))
        pairs = Counter((a, b) for order in bench.ORDERS for a, b in zip(order, order[1:]))
        self.assertEqual(pairs, Counter((i, j) for i in range(4) for j in range(4) if i != j))

    def test_report_mismatch_stops_before_native_loading(self):
        from unittest.mock import patch
        with patch.object(bench, "use_native") as load:
            with self.assertRaisesRegex(ValueError, "combined"):
                bench.run(bench.EXPECTED, bench.EXPECTED.with_name("native-default-v1.json"))
            with self.assertRaisesRegex(ValueError, "trusted release"):
                bench.run(bench.EXPECTED)
            load.assert_not_called()

    def test_published_samples_and_medians(self):
        control = json.loads(bench.EXPECTED.read_bytes())
        first = json.loads(bench.EXPECTED.with_name("native-team-v1.json").read_bytes())
        report = json.loads(bench.EXPECTED.with_name("native-interleaved-v1.json").read_bytes())
        self.assertEqual(report["reference"], digest(control))
        self.assertEqual(report["reference"], digest(bench.native_join.join_files([bench.EXPECTED])))
        self.assertEqual(report["game"], "team")
        self.assertEqual(report["warmup_per_treatment"], 1)
        self.assertEqual(len(report["samples"]), 32)
        self.assertEqual(len(report["medians"]), 2)
        for k in ("seed", "machine", "platform", "python"):
            self.assertEqual(report[k], control[k])
            self.assertEqual(first[k], control[k])
        self.assertEqual(first["library_sha256"], control["library_sha256"])
        self.assertEqual(first["repeats"], 5)
        self.assertEqual(len(first["cases"]), 2)
        for r in first["cases"]:
            row = next(x for x in control["cases"] if x["case"] == "team" and x["reverse"] == r["reverse"])
            self.assertEqual({k: v for k, v in r.items() if k != "timing"}, row)
            samples = r["timing"]["seconds"]
            self.assertEqual(len(samples["native"]), 5)
            self.assertEqual(len(samples["python"]), 5)
            self.assertEqual(round(median(samples["python"]) / median(samples["native"]), 4),
                             r["timing"]["median_speedup"])
        for i, order in enumerate((*bench.ORDERS, *reversed(bench.ORDERS)), 1):
            subset = [t for t in report["samples"] if t["round"] == i]
            self.assertEqual(tuple(2*t["reverse"] + t["native"] for t in subset), order)
            self.assertTrue(all(t["seconds"] > 0 and math.isfinite(t["seconds"]) for t in subset))
        for reverse in (False, True):
            s = next(r for r in report["medians"] if r["reverse"] == reverse)
            for mode in ("python", "native"):
                values = [t["seconds"] for t in report["samples"]
                          if t["reverse"] == reverse and t["native"] == (mode == "native")]
                self.assertEqual(s[mode], median(values))
            self.assertEqual(s["speedup"], s["python"] / s["native"])

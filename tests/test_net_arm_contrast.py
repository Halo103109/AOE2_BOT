"""Unit tests for tools.net_arm_contrast."""

from __future__ import annotations

import copy
import unittest

from tools.net_arm_contrast import SCHEMA, summarize

OUTCOME = {"win": 1.0, "loss": 0.0, "draw": 0.5, "timeout": 0.5}


def row(block, arm, utility, result="draw", *, mode="1v1", cluster="arabia:1", checksum=None):
    status = "win" if result in ("win", "loss") else result
    return {
        "block": block, "mode": mode, "cluster": cluster, "arm": arm, "utility": utility,
        "outcome": OUTCOME[result], "status": status,
        "checksum": checksum or f"{block}:{arm}:{utility}:{result}",
    }


def block(name, off, rule, net, **kw):
    return [row(name, "off", *off, **kw), row(name, "rule", *rule, **kw), row(name, "net", *net, **kw)]


def sample():
    rows = block("b1", (1.0, "loss"), (2.0, "draw"), (4.0, "win"), cluster="arabia:1")
    rows += block("b2", (0.0, "timeout"), (1.0, "win"), (1.0, "win"), cluster="arabia:2",
                  checksum=None)
    # b2: rule and net share one world.
    rows[4]["checksum"] = rows[5]["checksum"] = "same-world"
    # b3: all arms identical world, all time out; shares cluster with b1.
    rows += block("b3", (0.5, "timeout"), (0.5, "timeout"), (0.5, "timeout"), cluster="arabia:1")
    for r in rows[6:9]:
        r["checksum"] = "frozen"
    rows += block("t1", (3.0, "draw"), (1.0, "loss"), (5.0, "win"), mode="2v2", cluster="nomad:9")
    return rows


class SummarizeTest(unittest.TestCase):
    def test_means_counts_and_timeouts(self):
        out = summarize(sample(), draws=200)
        self.assertEqual(out["schema"], SCHEMA)
        one = out["modes"]["1v1"]
        self.assertEqual((one["blocks"], one["clusters"]), (3, 2))
        self.assertEqual(one["timeouts"], {"off": 2, "rule": 1, "net": 1})
        nr, no, ro = (one["contrasts"][k] for k in ("net-rule", "net-off", "rule-off"))
        self.assertAlmostEqual(nr["utility_mean"], 2.0 / 3)
        self.assertAlmostEqual(nr["outcome_mean"], 0.5 / 3)
        self.assertAlmostEqual(no["utility_mean"], 4.0 / 3)
        self.assertAlmostEqual(no["outcome_mean"], 1.5 / 3)
        self.assertAlmostEqual(ro["utility_mean"], 2.0 / 3)
        self.assertEqual([c["differing_blocks"] for c in (nr, no, ro)], [1, 2, 2])
        for c in (nr, no, ro):
            lo, hi = c["utility_ci95"]
            self.assertLessEqual(lo, c["utility_mean"] + 1e-12)
            self.assertGreaterEqual(hi, c["utility_mean"] - 1e-12)

    def test_single_cluster_has_no_interval(self):
        two = summarize(sample(), draws=50)["modes"]["2v2"]
        self.assertEqual(two["clusters"], 1)
        self.assertEqual(two["timeouts"], {"off": 0, "rule": 0, "net": 0})
        c = two["contrasts"]["rule-off"]
        self.assertEqual((c["utility_mean"], c["outcome_mean"]), (-2.0, -0.5))
        self.assertIsNone(c["utility_ci95"])
        self.assertIsNone(c["outcome_ci95"])

    def test_deterministic_seed_and_order_independent(self):
        rows = sample()
        a = summarize(rows, draws=300, seed=1)
        self.assertEqual(a, summarize(list(reversed(copy.deepcopy(rows))), draws=300, seed=1))
        self.assertEqual(summarize(rows)["seed"], 735)
        self.assertEqual(summarize(rows)["draws"], 2000)

    def test_cluster_bootstrap_resamples_whole_clusters(self):
        rows = block("a1", (0, "draw"), (0, "draw"), (1, "draw"), cluster="c1")
        rows += block("a2", (0, "draw"), (0, "draw"), (1, "draw"), cluster="c1")
        rows += block("z1", (0, "draw"), (0, "draw"), (3, "draw"), cluster="c2")
        ci = summarize(rows, draws=400)["modes"]["1v1"]["contrasts"]["net-off"]["utility_ci95"]
        # Cluster-level resampling yields only means 1, 5/3, 3 (not block-level 7/3 etc).
        self.assertGreaterEqual(ci[0], 1.0)
        self.assertLessEqual(ci[1], 3.0)
        self.assertEqual(ci, sorted(ci))

    def assertRejects(self, rows, text, **kw):
        with self.assertRaisesRegex(ValueError, text):
            summarize(rows, **kw)

    def test_structural_rejections(self):
        rows = sample()
        self.assertRejects([], "empty")
        self.assertRejects({"a": 1}, "iterable")
        self.assertRejects(rows + [copy.deepcopy(rows[0])], "duplicate arm")
        self.assertRejects(rows[1:], "missing arms: off")
        mixed = copy.deepcopy(rows)
        mixed[1]["cluster"] = "arabia:7"
        self.assertRejects(mixed, "mixes mode or cluster")
        mixed = copy.deepcopy(rows)
        mixed[2]["mode"] = "2v2"
        self.assertRejects(mixed, "mixes mode or cluster")
        gone = copy.deepcopy(rows)
        del gone[3]["checksum"]
        self.assertRejects(gone, "missing fields: checksum")
        self.assertRejects(["x"], "mapping")
        self.assertRejects(rows, "draws", draws=0)
        self.assertRejects(rows, "draws", draws=True)
        self.assertRejects(rows, "seed", seed=1.5)

    def test_value_rejections(self):
        cases = [
            ("arm", "control", "arm"), ("mode", "3v3", "mode"), ("block", "", "block"),
            ("cluster", 5, "cluster"), ("checksum", " ", "checksum"), ("status", "loss", "status"),
            ("utility", float("nan"), "utility"), ("utility", float("inf"), "utility"),
            ("utility", True, "utility"), ("utility", "1", "utility"), ("utility", 10**400, "utility"),
            ("outcome", 0.25, "outcome"), ("outcome", True, "outcome"),
        ]
        for key, value, text in cases:
            rows = sample()
            rows[0][key] = value
            with self.subTest(key=key, value=value):
                self.assertRejects(rows, text)

    def test_status_outcome_consistency(self):
        for status, outcome in (("win", 0.5), ("draw", 1.0), ("timeout", 0.0)):
            rows = sample()
            rows[0].update(status=status, outcome=outcome)
            with self.subTest(status=status):
                self.assertRejects(rows, "does not match")

    def test_same_checksum_must_agree(self):
        # b2 net shares "same-world" with rule; b3 arms all share "frozen".
        for idx, key, value in ((5, "utility", 9.0), (5, "outcome", 0.0), (8, "status", "draw")):
            rows = sample()
            rows[idx][key] = value
            with self.subTest(key=key):
                self.assertRejects(rows, "conflicting")

    def test_overflowing_difference_rejected(self):
        rows = block("b", (-1e308, "draw"), (0.0, "draw"), (1e308, "draw"))
        self.assertRejects(rows, "not finite")


if __name__ == "__main__":
    unittest.main()

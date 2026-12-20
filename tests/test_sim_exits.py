"""Checks for the controlled pre-failure forks and negative results."""
from copy import deepcopy
import json
import unittest

from sim import Rules
from tools import sim_exits as lab, sim_islands


class ExitStudyTests(unittest.TestCase):
    def test_private_prefix_and_unchanged_continuation(self):
        rules = Rules.load()
        plan = sim_islands.protocol()
        raw = sim_islands.trial(plan["cases"][0], dict(plan["clock"], limit_s=30), rules, False)
        snapshot = lab.pair_start(raw, 12, rules)
        start = snapshot[0].checksum()
        trigger = {"tick": 12, "owner": 1, "actor": next(iter(snapshot[0].units))}
        for option in (None, "clear_exits", "survey_building"):
            saved, metrics = lab.branch(snapshot, raw, trigger, option, 12)
            self.assertEqual(saved["branch"]["world"], start)
            self.assertEqual(metrics["window"]["elapsed_s"], 12)
            self.assertEqual(snapshot[0].checksum(), start)
            sim_islands.replay(json.loads(lab.canonical(saved)), rules)
        self.assertFalse(snapshot[1][1].clear_exits or snapshot[1][1].survey_building)
        self.assertRaises(ValueError, lab.intervene, snapshot[1], 1, "world")
        raw["events"][0]["tick"] = 1
        self.assertRaisesRegex(ValueError, "dynamics", lab.pair_start, raw, 12, rules)
        raw["actions"].pop(0)
        self.assertRaisesRegex(ValueError, "decision", lab.pair_start, raw, 12, rules)

    def test_checks_against_accidental_counting_as_economic_gain(self):
        report = json.loads(lab.PROTOCOL.with_name("exits-v1.json").read_bytes())
        plan = lab.protocol()
        self.assertEqual(report["mirror_checks"], lab.comparisons(report["rows"], plan))
        self.assertTrue(all(all(row.values()) for row in report["mirror_checks"].values()))
        self.assertFalse(report["training_eligible"])
        rows = report["rows"]
        for row in rows:
            a, b = [row["readings"][name] for name in ("base", "change")]
            self.assertFalse(b["final"]["rejected"])
            self.assertGreaterEqual(a["window"]["delivered"][0], b["window"]["delivered"][0])
            self.assertGreater(b["final"]["workers_lost"], a["final"]["workers_lost"])
            if row["spec"]["option"] == "clear_exits":
                self.assertEqual(b["window"]["all_released_s"], 3)
                self.assertEqual(b["final"]["initial_occupant_deliveries"], {})
        self.assertRaises(ValueError, lab.comparisons, rows[:-1], plan)
        bad = deepcopy(rows)
        bad[0]["readings"]["base"]["window"]["rejected"] = {}
        self.assertRaisesRegex(ValueError, "reproduce", lab.comparisons, bad, plan)
        bad = deepcopy(rows)
        bad[0]["readings"]["change"]["final"]["released"] = 9
        self.assertRaisesRegex(ValueError, "passenger", lab.comparisons, bad, plan)

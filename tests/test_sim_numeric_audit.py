"""Synthetic regressions plus a pinned-cache round trip when available."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

from sim import Rules
from tools import sim_catalog, sim_data, sim_numeric_audit as audit


class AuditTests(unittest.TestCase):
    def test_raw_resource_ids_are_independent_of_vector_order_and_cached_cost(self):
        row = dict(cost_entries=[[4, 1, 0], [3, 21, 1], [2, 5, 1], [3, 3, 1]],
                   time_s=11, cost={"stone": 24, "gold": 5})
        unit = SimpleNamespace(cost=(0, 0, 24, 5), seconds=11, producer="a")
        checks = audit.Comparison()
        checks.production("x", unit, row, "a")
        self.assertEqual(checks.checked, {"cost": 1, "seconds": 1, "producer": 1})
        self.assertRaisesRegex(ValueError, "producer", checks.production, "x", unit, row, "b")
        row["cost_entries"][1][0] = 2
        self.assertRaisesRegex(ValueError, "cost", checks.production, "x", unit, row)
        self.assertRaisesRegex(ValueError, "flag", audit.price, dict(cost_entries=[[0, 12, 0]]))
        self.assertRaisesRegex(ValueError, "entry", audit.price, dict(cost_entries=[[6, 1, 1]]))

    def test_unknown_delay_and_explicit_zeros_are_not_discarded(self):
        row = dict(attack_entries=[[4, 6], [4, 0], [8, -2], [2, 0]], displayed_attack=6,
                   range=0, min_range=0, reload_s=1.25, attack_delay_s=None, projectile_id=-1,
                   accuracy=100, projectiles=1)
        spec = SimpleNamespace(attacks=((4, 6), (8, -2), (2, 0)), attack=6, reach=0,
                               minimum=0, reload=1.25, windup=0, projectile=0,
                               needs_crew=False, accuracy=1, shots=1)
        check = audit.Comparison()
        self.assertRaisesRegex(ValueError, "windup", check.weapon, "x", spec, row, set())
        check.weapon("x", spec, row, {"no_animation_delay_assumed_zero"})
        self.assertEqual(check.exceptions, {"absent_delay": 1})
        self.assertNotIn("windup", check.checked)
        row["attack_entries"].pop()
        self.assertRaisesRegex(ValueError, "attacks", check.weapon, "x", spec, row, set())

    def test_missing_catalog_sections_are_not_an_empty_success(self):
        self.assertRaisesRegex(ValueError, "coverage", audit.reconcile, {},
                               {"types": {}, "techs": {}}, Rules.load())

    def test_count_summary_has_no_local_roster(self):
        report = sim_data.load(audit.SUMMARY)
        self.assertFalse(report["calibrated"])
        self.assertEqual(report["training_updates"], 0)
        for values in report["fields"].values():
            self.assertTrue(all(type(v) is int and v > 0 for v in values.values()))
        count = sim_data.load(sim_catalog.PUBLIC)
        self.assertEqual(report["fields"]["objects"]["cost"], count["objects"]["runtime"])
        self.assertEqual(report["fields"]["research"]["seconds"], count["research"]["runtime"])
        self.assertEqual(report["sample"], Rules.load(sim_data.ROOT/"sim"/"standard.json").fingerprint)

    @unittest.skipUnless(sim_data.LOCAL_RULES.is_file() and (sim_catalog.DEFAULT/"lookup.json").is_file()
                         and (sim_catalog.DEFAULT/"match.rules.json").is_file(), "local catalog not installed")
    def test_verified_catalog_and_negative_controls(self):
        rules, observed = audit.verified()
        self.assertEqual(observed, sim_data.load(audit.SUMMARY))
        cache = sim_data.load(sim_data.LOCAL_RULES)
        idx = sim_data.load(sim_catalog.DEFAULT/"lookup.json")
        unit = cache["units"][str(idx["types"]["knight"]["form_id"])]
        unit["los"] += 1
        self.assertRaisesRegex(ValueError, "sight", audit.reconcile, cache, idx, rules)
        unit["los"] -= 1
        tech = cache["techs"][str(idx["techs"]["feudal"]["id"])]
        tech["time_s"] += 1
        self.assertRaisesRegex(ValueError, "seconds", audit.reconcile, cache, idx, rules)

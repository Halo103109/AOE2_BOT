"""Synthetic unit tests for layout-grouped paired evaluation statistics.

Uses only in-memory synthetic records and one tiny synthetic sim world to check
field compatibility with battle.outcome. Never fits models or reads holdout runs.
"""
from __future__ import annotations

from copy import deepcopy
import json
from random import Random
import unittest

from training.tactical_clone import paired_metrics as pm


def make_metrics(**overrides):
    base = dict(
        utility=0.0, own_loss=0.0, enemy_loss=0.0,
        rider_hp=0, rider_deaths=0,
        worker_kills=0, worker_damage=0,
        spear_damage=0, tc_received=0, tc_inflicted=0,
        swings=1, never_fired=0,
        orders=2, decisions=4, withdrawals=0, all_withdraw=False, final_tick=40,
    )
    base.update(overrides)
    return base


def make_row(layout, riders, variant, reverse, policy, **metric_overrides):
    return dict(
        layout=layout, riders=riders, variant=variant,
        reverse=reverse, policy=policy, metrics=make_metrics(**metric_overrides),
    )


def pair_case(layout, riders, variant, cand_metrics, base_metrics, *,
              cand="search", base="blind", cand_rev=None, base_rev=None):
    return [
        make_row(layout, riders, variant, False, cand, **cand_metrics),
        make_row(layout, riders, variant, True, cand, **(cand_rev or cand_metrics)),
        make_row(layout, riders, variant, False, base, **base_metrics),
        make_row(layout, riders, variant, True, base, **(base_rev or base_metrics)),
    ]


class PairedMetricsTests(unittest.TestCase):
    def sample_rows(self):
        rows = []
        layout_deltas = [("L1", 12.0), ("L2", 4.0), ("L3", -2.0), ("L4", 18.0)]
        for layout, delta in layout_deltas:
            for riders in (1, 2):
                rows.extend(pair_case(
                    layout, riders, "clear",
                    dict(utility=50.0 + delta, enemy_loss=50.0, rider_hp=10,
                         worker_kills=1, worker_damage=25, spear_damage=0,
                         tc_received=0, swings=3, never_fired=0, orders=2,
                         decisions=4, withdrawals=0, all_withdraw=False, extra_note="ok"),
                    dict(utility=50.0, enemy_loss=50.0, rider_hp=20,
                         worker_kills=1, worker_damage=25, spear_damage=0,
                         tc_received=0, swings=3, never_fired=0, orders=3,
                         decisions=4, withdrawals=0, all_withdraw=False),
                ))
                rows.extend(pair_case(
                    layout, riders, "wall",
                    dict(utility=-10.0 + delta, own_loss=10.0, rider_hp=20,
                         worker_kills=0, spear_damage=20, tc_received=5,
                         swings=1, never_fired=0, orders=2,
                         decisions=4, withdrawals=2, all_withdraw=0),
                    dict(utility=-40.0, own_loss=40.0, rider_hp=80,
                         worker_kills=0, spear_damage=70, tc_received=15,
                         swings=1, never_fired=0, orders=4,
                         decisions=4, withdrawals=0, all_withdraw=0),
                ))
                # Extra unrelated policy in the same table should not disturb pairing.
                rows.append(make_row(layout, riders, "clear", False, "other", utility=1.0))
                rows.append(make_row(layout, riders, "clear", True, "other", utility=1.0))
        return rows

    def test_order_invariance_json_and_non_certification(self):
        rows = self.sample_rows()
        ref = pm.compare(rows, "search", "blind", seed=17, draws=400)
        encoded = json.dumps(ref, allow_nan=False)
        self.assertEqual(json.loads(encoded), ref)
        self.assertEqual(ref["schema"], pm.SCHEMA)
        self.assertIs(ref["certified_real_game"], False)
        self.assertIn("do not certify", ref["note"])
        self.assertEqual(set(ref["directions"]), set(pm.BETTER))
        self.assertEqual(ref["directions"]["utility"], "higher")
        self.assertEqual(ref["directions"]["worker_kills"], "higher")
        for key in ("rider_hp", "spear_damage", "tc_received",
                    "never_fired", "all_withdraw", "orders"):
            self.assertEqual(ref["directions"][key], "lower")

        # Generator input, reversed order, and multiple random shuffles match exactly.
        self.assertEqual(ref, pm.compare((r for r in rows), "search", "blind", seed=17, draws=400))
        self.assertEqual(ref, pm.compare(list(reversed(rows)), "search", "blind", seed=17, draws=400))
        for shuffle_seed in (1, 7, 42, 99, 2026):
            mixed = list(rows)
            Random(shuffle_seed).shuffle(mixed)
            self.assertEqual(ref, pm.compare(mixed, "search", "blind", seed=17, draws=400))

    def test_swap_antisymmetry_and_mirror_collapsing(self):
        rows = []
        # Deliberately asymmetric mirror directions to verify averaging & tracking.
        rows.extend(pair_case(
            "L1", 1, "clear",
            dict(utility=10.0, rider_hp=12, worker_kills=1, orders=2),
            dict(utility=0.0, rider_hp=24, worker_kills=0, orders=4),
            cand_rev=dict(utility=6.0, rider_hp=8, worker_kills=1, orders=2),
            base_rev=dict(utility=0.0, rider_hp=20, worker_kills=0, orders=4),
        ))
        rows.extend(pair_case(
            "L2", 1, "clear",
            dict(utility=20.0, rider_hp=10, worker_kills=1, orders=1),
            dict(utility=4.0, rider_hp=30, worker_kills=1, orders=3),
        ))
        fwd = pm.compare(rows, "search", "blind", seed=23, draws=500)
        rev = pm.compare(rows, "blind", "search", seed=23, draws=500)

        self.assertIn("mirror_asymmetry_observed", fwd["flags"])
        self.assertEqual(fwd["counts"]["cases"], 2)
        self.assertEqual(fwd["counts"]["paired_runs"], 4)
        self.assertEqual(fwd["counts"]["mirror_mismatches"], {"candidate": 1, "baseline": 1})
        # L1 mirror-averaged utility delta = (10 + 6) / 2 = 8; L2 = 16 -> mean = 12.
        self.assertEqual(fwd["overall"]["metrics"]["utility"]["delta"], 12.0)
        # L1 rider_hp delta = (-12 + -12) / 2 = -12; L2 = -20 -> mean = -16, better="lower".
        hp = fwd["overall"]["metrics"]["rider_hp"]
        self.assertEqual(hp["delta"], -16.0)
        self.assertEqual(hp["better"], "lower")
        self.assertEqual(hp["layouts_better"], 2)
        self.assertEqual(hp["layouts_worse"], 0)

        for name in pm.BETTER:
            a, b = fwd["overall"]["metrics"][name], rev["overall"]["metrics"][name]
            self.assertEqual(a["candidate"], b["baseline"])
            self.assertEqual(a["baseline"], b["candidate"])
            self.assertEqual(a["delta"], -b["delta"])
            self.assertEqual(a["layouts_better"], b["layouts_worse"])
            self.assertEqual(a["layouts_worse"], b["layouts_better"])
            self.assertEqual(a["layouts_tied"], b["layouts_tied"])
            self.assertEqual(a["ci95"], [-b["ci95"][1], -b["ci95"][0]])

    def test_layout_equal_weighting_resists_case_count_imbalance(self):
        rows = []
        # Layout L1 has 4 rider sizes (+12 each); Layout L2 has only 1 rider size (-12).
        # Naive case pooling would yield +7.2; equal layout-family weight yields 0.0.
        for riders in (1, 2, 3, 4):
            rows.extend(pair_case(
                "L1", riders, "clear",
                dict(utility=12.0, rider_hp=10, spear_damage=4, orders=2),
                dict(utility=0.0, rider_hp=22, spear_damage=10, orders=4),
            ))
        rows.extend(pair_case(
            "L2", 1, "clear",
            dict(utility=-12.0, rider_hp=30, spear_damage=20, orders=6),
            dict(utility=0.0, rider_hp=18, spear_damage=14, orders=4),
        ))
        report = pm.compare(rows, "search", "blind", seed=17, draws=1000)
        for scope in (report["overall"], report["by_variant"]["clear"]):
            util = scope["metrics"]["utility"]
            self.assertEqual(scope["layout_count"], 2)
            self.assertEqual(scope["cases"], 5)
            self.assertEqual(scope["paired_runs"], 10)
            self.assertEqual(util["delta"], 0.0)
            self.assertEqual(util["layouts_better"], 1)
            self.assertEqual(util["layouts_worse"], 1)
            self.assertEqual(util["ci95"], [-12.0, 12.0])
            self.assertEqual(scope["metrics"]["rider_hp"]["delta"], 0.0)
            self.assertEqual(scope["metrics"]["spear_damage"]["delta"], 0.0)
            self.assertEqual(scope["metrics"]["orders"]["delta"], 0.0)

    def test_single_layout_reports_point_estimate_only(self):
        rows = []
        for riders in (1, 2):
            rows.extend(pair_case("L1", riders, "clear", dict(utility=10.0), dict(utility=2.0)))
            rows.extend(pair_case("L1", riders, "wall", dict(utility=-4.0), dict(utility=-12.0)))
        report = pm.compare(rows, "search", "blind", seed=17, draws=200)
        self.assertIn("single_layout_point_estimate_only", report["flags"])
        self.assertEqual(report["overall"]["layout_count"], 1)
        self.assertIsNone(report["overall"]["ci_method"])
        for m in report["overall"]["metrics"].values():
            self.assertIsNone(m["ci95"])
        self.assertEqual(report["overall"]["metrics"]["utility"]["delta"], 8.0)
        for v in ("clear", "wall"):
            self.assertIsNone(report["by_variant"][v]["ci_method"])
            self.assertIsNone(report["by_variant"][v]["metrics"]["utility"]["ci95"])

        # Add a second layout only on "clear": overall and clear get CIs, wall stays point-only.
        rows.extend(pair_case("L2", 1, "clear", dict(utility=14.0), dict(utility=2.0)))
        mixed = pm.compare(rows, "search", "blind", seed=17, draws=200)
        self.assertNotIn("single_layout_point_estimate_only", mixed["flags"])
        self.assertIsNotNone(mixed["overall"]["metrics"]["utility"]["ci95"])
        self.assertIsNotNone(mixed["by_variant"]["clear"]["metrics"]["utility"]["ci95"])
        self.assertIsNone(mixed["by_variant"]["wall"]["metrics"]["utility"]["ci95"])

    def test_all_withdraw_policy_is_exposed_across_metrics_and_variants(self):
        rows = []
        for layout in ("L1", "L2", "L3", "L4"):
            rows.extend(pair_case(
                layout, 1, "clear",
                dict(utility=0.0, rider_hp=0, worker_kills=0, spear_damage=0, tc_received=0,
                     swings=0, never_fired=1, orders=1, decisions=5, withdrawals=5,
                     all_withdraw=True, final_tick=50),
                dict(utility=50.0, enemy_loss=50.0, rider_hp=0, worker_kills=1,
                     worker_damage=25, spear_damage=0, tc_received=0, swings=3,
                     never_fired=0, orders=2, decisions=5, withdrawals=0,
                     all_withdraw=False, final_tick=30),
                cand="withdraw", base="blind",
            ))
            rows.extend(pair_case(
                layout, 1, "wall",
                dict(utility=0.0, rider_hp=0, worker_kills=0, spear_damage=0, tc_received=0,
                     swings=0, never_fired=1, orders=1, decisions=5, withdrawals=5,
                     all_withdraw=True, final_tick=50),
                dict(utility=-70.0, own_loss=70.0, rider_hp=120, rider_deaths=1,
                     worker_kills=0, spear_damage=100, tc_received=20, swings=1,
                     never_fired=0, orders=2, decisions=5, withdrawals=0,
                     all_withdraw=False, final_tick=30),
                cand="withdraw", base="blind",
            ))
        report = pm.compare(rows, "withdraw", "blind", seed=17, draws=300)
        self.assertIn("candidate_all_withdraw", report["flags"])
        self.assertNotIn("baseline_all_withdraw", report["flags"])
        ov = report["overall"]["metrics"]
        self.assertEqual(ov["utility"]["delta"], 10.0)
        self.assertEqual(ov["rider_hp"]["delta"], -60.0)
        self.assertEqual(ov["spear_damage"]["delta"], -50.0)
        self.assertEqual(ov["tc_received"]["delta"], -10.0)
        self.assertEqual(ov["worker_kills"]["delta"], -0.5)
        self.assertEqual(ov["worker_kills"]["layouts_worse"], 4)
        self.assertEqual(ov["never_fired"]["candidate"], 1.0)
        self.assertEqual(ov["never_fired"]["layouts_worse"], 4)
        self.assertEqual(ov["all_withdraw"]["candidate"], 1.0)
        self.assertEqual(ov["all_withdraw"]["layouts_worse"], 4)
        self.assertEqual(ov["orders"]["delta"], -1.0)
        self.assertEqual(report["by_variant"]["clear"]["metrics"]["utility"]["delta"], -50.0)
        self.assertEqual(report["by_variant"]["clear"]["metrics"]["worker_kills"]["delta"], -1.0)
        self.assertEqual(report["by_variant"]["wall"]["metrics"]["utility"]["delta"], 70.0)
        self.assertEqual(report["by_variant"]["wall"]["metrics"]["spear_damage"]["delta"], -100.0)

        swapped = pm.compare(rows, "blind", "withdraw", seed=17, draws=300)
        self.assertIn("baseline_all_withdraw", swapped["flags"])
        self.assertNotIn("candidate_all_withdraw", swapped["flags"])

    def test_multi_seed_determinism_and_ci_bounds(self):
        rows = self.sample_rows()
        reports = [pm.compare(rows, "search", "blind", seed=s, draws=600) for s in (3, 17, 99)]
        for r in reports[1:]:
            self.assertEqual(r["overall"]["metrics"]["utility"]["delta"],
                             reports[0]["overall"]["metrics"]["utility"]["delta"])
        self.assertEqual(reports[1], pm.compare(rows, "search", "blind", seed=17, draws=600))
        # Layout deltas in sample_rows: utility deltas are 15 + layout_delta -> [13, 19, 27, 33].
        for r in reports:
            lo, hi = r["overall"]["metrics"]["utility"]["ci95"]
            self.assertGreaterEqual(lo, 13.0)
            self.assertLessEqual(hi, 33.0)
            self.assertLessEqual(lo, hi)

        # Constant layout deltas produce a collapsed CI [c, c].
        const = (
            pair_case("L1", 1, "clear", dict(utility=5.0), dict(utility=1.0))
            + pair_case("L2", 1, "clear", dict(utility=5.0), dict(utility=1.0))
        )
        c_rep = pm.compare(const, "search", "blind", seed=17, draws=200)
        self.assertEqual(c_rep["overall"]["metrics"]["utility"]["ci95"], [4.0, 4.0])

    def test_missing_direction_duplicate_and_unpaired_rejected(self):
        base = pair_case("L1", 1, "clear", dict(utility=5.0), dict(utility=1.0))

        # Missing reverse=True on both policies.
        no_true = [r for r in base if r["reverse"] is False]
        with self.assertRaisesRegex(ValueError, "mirror direction"):
            pm.compare(no_true, "search", "blind")

        # Missing reverse=False on both policies.
        no_false = [r for r in base if r["reverse"] is True]
        with self.assertRaisesRegex(ValueError, "mirror direction"):
            pm.compare(no_false, "search", "blind")

        # Missing partner (only candidate or only baseline).
        with self.assertRaisesRegex(ValueError, "unpaired"):
            pm.compare(base[:-1], "search", "blind")
        with self.assertRaisesRegex(ValueError, "unpaired"):
            pm.compare(base[1:], "search", "blind")

        # Duplicate record for candidate, baseline, or unrelated policy.
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pm.compare(base + [deepcopy(base[0])], "search", "blind")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pm.compare(base + [deepcopy(base[2])], "search", "blind")
        extra = make_row("L1", 1, "clear", False, "other")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pm.compare(base + [extra, deepcopy(extra)], "search", "blind")

        # Missing policy or empty input.
        with self.assertRaises(ValueError):
            pm.compare([], "search", "blind")
        with self.assertRaises(ValueError):
            pm.compare(base, "missing", "blind")
        with self.assertRaises(ValueError):
            pm.compare(base, "search", "search")

    def test_invalid_numbers_and_schema_rejected(self):
        base = pair_case("L1", 1, "clear", dict(utility=-5.5), dict(utility=-1.0))
        # Sanity: negative utility is valid.
        self.assertEqual(pm.compare(base, "search", "blind")["overall"]["metrics"]["utility"]["delta"], -4.5)

        bad_metrics = [
            dict(utility=float("nan")),
            dict(utility=float("inf")),
            dict(utility=float("-inf")),
            dict(utility=True),
            dict(spear_damage=float("nan")),
            dict(rider_hp=-1),
            dict(spear_damage=-0.5),
            dict(tc_received=-1),
            dict(own_loss=-0.01),
            dict(worker_kills=-1),
            dict(worker_kills=1.0),
            dict(orders=True),
            dict(orders=-1),
            dict(final_tick=10.5),
            dict(never_fired=2),
            dict(never_fired=0.0),
            dict(all_withdraw="true"),
            dict(decisions=2, withdrawals=3),
        ]
        for bad in bad_metrics:
            rows = deepcopy(base)
            rows[0]["metrics"].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pm.compare(rows, "search", "blind")

        # Missing metric field.
        rows = deepcopy(base)
        rows[0]["metrics"].pop("tc_received")
        with self.assertRaisesRegex(ValueError, "missing metrics"):
            pm.compare(rows, "search", "blind")

        # Invalid top-level row fields and compare arguments.
        bad_rows = [
            dict(layout=""), dict(layout="   "), dict(layout=1),
            dict(riders=0), dict(riders=-2), dict(riders=True), dict(riders=1.0),
            dict(variant=""), dict(reverse=1), dict(reverse="False"),
            dict(policy=""), dict(metrics="bad"),
        ]
        for bad in bad_rows:
            rows = deepcopy(base)
            rows[0].update(bad)
            with self.subTest(bad_row=bad), self.assertRaises(ValueError):
                pm.compare(rows, "search", "blind")

        for field in ("layout", "riders", "variant", "reverse", "policy", "metrics"):
            rows = deepcopy(base)
            rows[0].pop(field)
            with self.subTest(missing=field), self.assertRaisesRegex(ValueError, "missing row"):
                pm.compare(rows, "search", "blind")

        for kwargs in (dict(seed=True), dict(seed=1.5), dict(draws=0), dict(draws=-5), dict(draws=True)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                pm.compare(base, "search", "blind", **kwargs)
        for bad_iterable in ("abc", b"abc", {"a": 1}, 123, ["not-a-dict"]):
            with self.subTest(rows=bad_iterable), self.assertRaises(ValueError):
                pm.compare(bad_iterable, "search", "blind")

    def test_matches_battle_outcome_fields(self):
        from sim import Grid, Rules, Slot, World
        from training.tactical_clone.battle import outcome

        rules = Rules.load()
        roles = dict(mounted="knight", target="villager", light="spearman",
                     heavy="pikeman", fort="town_center")
        w = World(Grid.plain(40, 20), [Slot(1, age=3), Slot(2, age=3)],
                  seed=1, rules=rules, hz=10, limit_s=2, trace=True)
        w.spawn(1, "knight", (10.5, 10.5))
        w.spawn(2, "villager", (13.5, 10.5))
        w.advance({}, until=1)
        out = outcome(w, roles)
        out.update(orders=1, decisions=1, withdrawals=0, all_withdraw=False, final_tick=w.tick)
        rows = [
            dict(layout="S1", riders=1, variant="clear", reverse=rev, policy=pol, metrics=dict(out))
            for pol in ("cand", "base") for rev in (False, True)
        ]
        report = pm.compare(rows, "cand", "base", seed=17, draws=100)
        self.assertEqual(report["overall"]["metrics"]["utility"]["delta"], 0.0)
        self.assertIsNone(report["overall"]["metrics"]["utility"]["ci95"])


if __name__ == "__main__":
    unittest.main()

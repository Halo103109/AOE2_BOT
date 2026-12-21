"""Offline tests for the E03/E04 simulated camp teacher (well under 10 s)."""
from __future__ import annotations

from dataclasses import replace
import unittest
from unittest import mock

from sim import Rules
from tools.sim_camp_payback import OWNER, build_initial_world
from training.apprentice import camp_teacher as T
from training.apprentice.split_check import audit

FORBIDDEN = ("group", "map", "seed", "seat", "id", "label", "none", "immediate", "delayed", "i")


def geometry(spec):
    return (
        tuple((n.pos, n.amount) for n in spec.nodes),
        tuple((d.kind, d.pos) for d in spec.existing_depots),
        spec.crew_center,
        len(spec.crew_roles),
    )


class CaseTests(unittest.TestCase):
    def test_cases_are_reproducible_bounded_and_geometrically_distinct(self):
        self.assertEqual(T.get_case("wood", 7), T.get_case("wood", 7))
        for resource in T.RESOURCES:
            shapes = {geometry(T.get_case(resource, i)) for i in range(120)}
            self.assertGreaterEqual(len(shapes), 100)
        self.assertEqual(len({tuple(T.params(i).values()) for i in range(T.CASES)}), T.CASES)
        for bad in (-1, T.CASES, True, 1.0, "3"):
            with self.assertRaises(ValueError):
                T.get_case("wood", bad)
        with self.assertRaises(ValueError):
            T.get_case("food", 0)
        with self.assertRaises(ValueError):
            T.sample("wood", 0, mirror=1)

    def test_features_are_fixed_per_topic_visible_ints_and_mirror_invariant(self):
        keys = {"E03": set(), "E04": set()}
        for i in range(12):
            for resource in T.RESOURCES:
                spec = T.get_case(resource, i)
                rows = []
                for mirror in (False, True):
                    world, _ = build_initial_world(spec, mirror=mirror)
                    rows.append(T.features(resource, world.observe(OWNER), world.players[OWNER].types))
                self.assertEqual(rows[0], rows[1])
                x = rows[0]
                keys[T.TOPIC[resource]].add(frozenset(x))
                self.assertTrue(all(type(v) is int for v in x.values()))
                self.assertFalse({k for k in x if k in FORBIDDEN or k.endswith("_id")})
        self.assertEqual([len(v) for v in keys.values()], [1, 1])
        self.assertEqual(next(iter(keys["E04"])) - next(iter(keys["E03"])), {"stone"})

    def test_tie_rule_is_fixed_and_conservative(self):
        self.assertEqual(T.label_from({"none": 0, "immediate": 10, "delayed": -5}, 10), "none")
        self.assertEqual(T.label_from({"none": 0, "immediate": 11, "delayed": 5}, 10), "delayed")
        self.assertEqual(T.label_from({"none": 0, "immediate": 40, "delayed": 29}, 10), "immediate")
        self.assertEqual(T.label_from({"none": -1, "immediate": -1, "delayed": -1}, 0), "none")


class SampleTests(unittest.TestCase):
    def check_row(self, row, ev, resource, i):
        self.assertEqual(set(row), {"topic", "group", "x", "legal", "label"})
        self.assertEqual(row["topic"], T.TOPIC[resource])
        self.assertEqual(row["group"], f"camp:{i}")
        self.assertEqual(row["legal"], ["none", "immediate", "delayed"])
        self.assertIn(row["label"], row["legal"])
        self.assertTrue(ev["trainable"])
        self.assertIsNone(ev["failure"])
        self.assertEqual(row["x"], ev["features"])
        arms = ev["arms"]
        base = arms["none"]
        for name, arm in arms.items():
            # The score is the measured banked delta, never derived from case parameters.
            self.assertEqual(arm["score"], sum(arm["net_vs_none"]))
            if name != "none":
                vs = ev["vs_none"][name]
                self.assertEqual(arm["net_vs_none"], [g - c for g, c in zip(vs["gross_delivery"], vs["cost"])])
                self.assertEqual(vs["gross_delivery"], [a - b for a, b in zip(arm["delivered"], base["delivered"])])
        scores = {a: arms[a]["score"] for a in T.ARMS}
        self.assertEqual(row["label"], T.label_from(scores, ev["tie_margin"]))
        self.assertTrue(arms["immediate"]["built"])

    def test_thin_patch_teaches_none_reproducibly_and_mirrors(self):
        row, ev = T.sample("wood", 0)
        self.check_row(row, ev, "wood", 0)
        self.assertEqual(row["label"], "none")
        self.assertEqual(ev["arms"]["immediate"]["score"], -100)  # 120 wood patch: camp never repays
        self.assertTrue(ev["dominates_all"])
        again, ev2 = T.sample("wood", 0)
        self.assertEqual((row, ev), (again, ev2))
        mrow, mev = T.sample("wood", 0, mirror=True)
        self.assertEqual(mrow, row)
        self.assertEqual({a: v["score"] for a, v in mev["arms"].items()},
                         {a: v["score"] for a, v in ev["arms"].items()})

    def test_far_rich_stone_teaches_immediate_with_rate_caveat(self):
        row, ev = T.sample("stone", 2)
        self.check_row(row, ev, "stone", 2)
        self.assertEqual(row["label"], "immediate")
        self.assertEqual(row["x"]["stone"], 1)
        self.assertGreater(ev["vs_none"]["immediate"]["gross_delivery"][3], 100)
        self.assertFalse(ev["dominates_all"])  # wood spent for stone: label needs the declared 1:1 parity

    def test_unbuildable_camp_is_not_reported_as_a_demonstration(self):
        real = T.get_case

        def broke(resource, i):
            return replace(real(resource, i), stock=(0, 0, 0, 0))

        with mock.patch.object(T, "get_case", broke):
            row, ev = T.sample("wood", 0)
        self.assertIsNone(row)
        self.assertFalse(ev["trainable"])
        self.assertIn("immediate not built: insufficient_resources", ev["failure"])
        self.assertEqual(ev["arms"]["immediate"]["score"], 0)

    def test_both_topics_pass_the_real_training_boundary(self):
        rows = [T.sample("wood", 0)[0], T.sample("stone", 2)[0]]
        checked = audit(dict(train=rows, validation=[], final=[]), strict=True)
        self.assertTrue(checked["ok"])
        self.assertTrue(all("haul_min_tenths" in row["x"] for row in rows))

    def test_rejected_orders_cannot_teach(self):
        actual = T.run_scenario

        def reject(*args, **kwargs):
            report = actual(*args, **kwargs)
            report["arms"]["none"]["rejected_orders"].append({"reason": "fixture"})
            return report

        with mock.patch.object(T, "run_scenario", reject):
            row, evidence = T.sample("wood", 0)
        self.assertIsNone(row)
        self.assertIn("rejected orders", evidence["failure"])

    def test_rules_fingerprint_is_the_public_reference(self):
        self.assertEqual(T._rules().fingerprint, Rules.load().fingerprint)


if __name__ == "__main__":
    unittest.main()

"""Offline tests for the exact-integer camp feature reference (no sim)."""
from __future__ import annotations

from math import dist
import random
import unittest

from tools.bridge_camp import _round_sqrt, features

W, D, N = [(1000, 1400)], [(1000, 1400)], [(1500, 1400, 100)]


def teacher_float(resource, workers, depots, nodes, wood, cost):
    """Independent copy of camp_teacher.features in float tiles (oracle)."""
    tile = lambda p: (p[0] / 100, p[1] / 100)
    w, d = [tile(p) for p in workers], [tile(p) for p in depots]
    patch = [(tile(p), p[2]) for p in nodes if p[2] > 0]
    c = (sum(p[0][0] for p in patch) / len(patch), sum(p[0][1] for p in patch) / len(patch))
    crew = (sum(p[0] for p in w) / len(w), sum(p[1] for p in w) / len(w))
    hauls = sorted(min(dist(p, q) for q in d) for p, _ in patch)
    raw = {"haul_min_tenths": 10 * hauls[0], "haul_max_tenths": 10 * hauls[-1],
           "crew_to_patch_tenths": 10 * dist(crew, c),
           "spread_tenths": 10 * max(dist(p, c) for p, _ in patch)}
    amount = sum(a for _, a in patch)
    x = {"workers": len(w), "patch_nodes": len(patch), "patch_amount": amount,
         "amount_per_worker": amount // len(w), "accepting_depots": len(d),
         "depots_within_8": sum(1 for q in d if dist(q, c) <= 8),
         "cost_wood": cost, "bank_margin": wood - cost if cost else 0,
         **{k: round(v) for k, v in raw.items()}}
    if resource != "wood":
        x["stone"] = int(resource == "stone")
    return x, raw


class BridgeCampTest(unittest.TestCase):
    def test_worked_example_and_keys(self):
        x = features("wood", [(1200, 1400), (1300, 1400)], [(1000, 1400)],
                     [(2000, 1400, 60), (2000, 1600, 90)], 180, 100)
        self.assertEqual(x, {
            "workers": 2, "patch_nodes": 2, "patch_amount": 150, "amount_per_worker": 75,
            "haul_min_tenths": 100, "haul_max_tenths": 102, "accepting_depots": 1,
            "depots_within_8": 0, "crew_to_patch_tenths": 76, "spread_tenths": 10,
            "cost_wood": 100, "bank_margin": 80})
        self.assertTrue(all(type(v) is int for v in x.values()))

    def test_topics_and_budget(self):
        self.assertNotIn("stone", features("wood", W, D, N, 0, 100))
        self.assertEqual(features("gold", W, D, N, 0, 100)["stone"], 0)
        self.assertEqual(features("stone", W, D, N, 0, 100)["stone"], 1)
        for wood, cost, margin in ((180, 100, 80), (60, 100, -40), (100, 100, 0), (50, 0, 0)):
            x = features("wood", W, D, N, wood, cost)
            self.assertEqual((x["cost_wood"], x["bank_margin"]), (cost, margin))

    def test_exact_half_rounds_to_even(self):
        for q, k, want in ((25, 10, 0), (225, 10, 2), (625, 10, 2), (1225, 10, 4),
                           (626, 10, 3), (624, 10, 2), (0, 10, 0), (2, 1, 1), (3, 1, 2)):
            self.assertEqual(_round_sqrt(q, k), want, (q, k))
        haul = lambda node: features("wood", W, [(0, 0)], [node], 0, 0)["haul_min_tenths"]
        self.assertEqual([haul((9, 12, 1)), haul((15, 20, 1)), haul((21, 28, 1))], [2, 2, 4])
        # Crew centroid 15/3 hundredths from the patch: 0.5 tenths, a rational tie.
        x = features("wood", [(0, 0), (0, 0), (15, 0)], D, [(0, 0, 5)], 0, 0)
        self.assertEqual(x["crew_to_patch_tenths"], 0)

    def test_nearest_points_and_eight_tile_boundary(self):
        nodes = [(0, 0, 5), (200, 0, 5)]  # centroid (100, 0)
        x = features("gold", W, [(580, 640), (580, 641), (100, 0)], nodes, 0, 0)
        self.assertEqual(x["depots_within_8"], 2)  # exactly 800 counts, 800.8 does not
        self.assertEqual(x["haul_min_tenths"], 10)
        x = features("gold", W, [(5000, 0), (0, 300)], [(0, 0, 5), (5000, 400, 5)], 0, 0)
        self.assertEqual((x["haul_min_tenths"], x["haul_max_tenths"]), (30, 40))

    def test_mirror_permutation_and_duplicates(self):
        rng = random.Random(7)
        for _ in range(200):
            pts = lambda k, a: [(rng.randrange(4800), rng.randrange(3000)) + a() for _ in range(k)]
            args = (pts(rng.randint(1, 6), tuple), pts(rng.randint(1, 3), tuple),
                    pts(rng.randint(1, 3), lambda: (rng.randrange(1, 500),)))
            base = features("stone", *args, 120, 100)
            for f in (lambda p: (4800 - p[0],) + p[1:], lambda p: (p[0], 3000 - p[1]) + p[2:],
                      lambda p: (p[1], p[0]) + p[2:]):
                self.assertEqual(features("stone", *[[f(p) for p in a] for a in args], 120, 100), base)
            shuffled = [rng.sample(a, len(a)) for a in args]
            self.assertEqual(features("stone", *shuffled, 120, 100), base)
        x = features("wood", W * 3, D * 2, N * 2, 0, 0)
        self.assertEqual((x["workers"], x["accepting_depots"], x["patch_nodes"]), (3, 2, 2))

    def test_matches_float_teacher_away_from_ties(self):
        rng = random.Random(11)
        checked = 0
        for _ in range(2000):
            pts = lambda k, a: [(rng.randrange(4800), rng.randrange(3000)) + a() for _ in range(k)]
            args = (rng.choice(("wood", "gold", "stone")), pts(rng.randint(1, 8), tuple),
                    pts(rng.randint(1, 4), tuple),
                    pts(rng.randint(1, 4), lambda: (rng.randrange(0, 400),)),
                    rng.randrange(400), rng.choice((0, 100, 175)))
            if not any(n[2] for n in args[3]):
                continue
            want, raw = teacher_float(*args)
            if any(abs(v % 1 - 0.5) < 1e-6 for v in raw.values()):
                continue
            self.assertEqual(features(*args), want)
            checked += 1
        self.assertGreater(checked, 1500)

    def test_zero_amount_nodes_are_not_visible_patch(self):
        x = features("wood", W, D, [(1500, 1400, 0), (1600, 1400, 40)], 0, 0)
        self.assertEqual((x["patch_nodes"], x["patch_amount"], x["haul_min_tenths"]), (1, 40, 60))
        with self.assertRaises(ValueError):
            features("wood", W, D, [(1500, 1400, 0)], 0, 0)

    def test_rejects_bad_inputs(self):
        bad = [("iron", W, D, N, 0, 0), (b"wood", W, D, N, 0, 0),
               ("wood", [], D, N, 0, 0), ("wood", W, [], N, 0, 0), ("wood", W, D, [], 0, 0),
               ("wood", [(True, 1)], D, N, 0, 0), ("wood", [(1.0, 1)], D, N, 0, 0),
               ("wood", [(-1, 1)], D, N, 0, 0), ("wood", W, [(1, 2, 3)], N, 0, 0),
               ("wood", W, D, [(1, 2)], 0, 0), ("wood", W, D, [(1, 2, -5)], 0, 0),
               ("wood", W, D, [(1, 2, False)], 0, 0), ("wood", W, D, N, True, 0),
               ("wood", W, D, N, 0, False), ("wood", W, D, N, -1, 0), ("wood", W, D, N, 0, -100),
               ("wood", W, D, N, 0.0, 0), ("wood", "12", D, N, 0, 0), ("wood", W, ["ab"], N, 0, 0),
               ("wood", iter(W), D, N, 0, 0), ("wood", [5], D, N, 0, 0)]
        for args in bad:
            with self.assertRaises(ValueError, msg=repr(args)):
                features(*args)


if __name__ == "__main__":
    unittest.main()

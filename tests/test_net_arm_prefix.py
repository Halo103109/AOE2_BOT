"""Unit tests for tools.net_arm_prefix; standard library only."""

from copy import deepcopy
import unittest

from tools.net_arm_prefix import audit


def make_order(**overrides):
    row = {
        "tick": 10,
        "actor": 7,
        "target": 12,
        "inputs": list(range(12)),
        "scores": [-5, 0, 3, 14],
        "budget": [120, 45.5, 80, 0],
        "blocked": [],
        "item": "archer",
    }
    row.update(overrides)
    return row


def make_run(orders, checksum="world-a", **extra):
    return {"checksum": checksum, "orders": orders, **extra}


class PrefixAuditTests(unittest.TestCase):
    def test_no_divergence_empty_and_identical_runs(self):
        self.assertEqual(
            audit(make_run([], "same"), make_run([], "same", arm="rule")),
            {"index": None, "tick": None, "same_world": True},
        )
        a = make_run([
            make_order(tick=0, target=None, blocked=["low_wood", "cooldown"], completed=35),
            make_order(tick=25, budget=[100, 50, 45, 0], item="skirmisher"),
        ], "same", arm="base")
        b = make_run([
            make_order(tick=0, target=None, blocked=["low_wood", "cooldown"], completed=40),
            make_order(tick=25, budget=[100.0, 50.0, 45.0, 0.0], item="skirmisher", extra=True),
        ], "same", arm="net")
        snap_a, snap_b = deepcopy(a), deepcopy(b)
        self.assertEqual(audit(a, b), {"index": None, "tick": None, "same_world": True})
        self.assertEqual(audit(b, a), {"index": None, "tick": None, "same_world": True})
        self.assertEqual((a, b), (snap_a, snap_b))

    def test_three_arm_divergence_and_downstream_differences(self):
        shared = make_order(tick=0, blocked=["cooldown"], item="archer", completed=35)
        base = make_run([
            shared,
            make_order(tick=15, item="archer", completed=50),
            make_order(tick=30, actor=9, target=None, scores=[-1, -2, -3, -4], blocked=["pop"]),
        ], "world-base")
        net = make_run([
            make_order(tick=0, blocked=["cooldown"], item="archer", completed=99),
            make_order(tick=15, item="skirmisher", completed=41),
        ], "world-net")
        rule = make_run([
            make_order(tick=0, blocked=["cooldown"], item="archer"),
            make_order(tick=15, item="skirmisher"),
            make_order(tick=22, item="archer", budget=[10, 20, 30, 40]),
        ], "world-base")
        self.assertEqual(audit(base, net), {"index": 1, "tick": 15, "same_world": False})
        self.assertEqual(audit(net, base), {"index": 1, "tick": 15, "same_world": False})
        self.assertEqual(audit(base, rule), {"index": 1, "tick": 15, "same_world": True})

    def test_divergence_at_index_zero(self):
        a = make_run([make_order(tick=0, item="archer")], "same-end")
        b = make_run([make_order(tick=0, item="skirmisher"), make_order(tick=40)], "same-end")
        self.assertEqual(audit(a, b), {"index": 0, "tick": 0, "same_world": True})

    def test_prefix_mismatches_and_blocked_divergence_rejected(self):
        diffs = [
            {"tick": 11}, {"actor": 8}, {"target": None}, {"target": 13},
            {"inputs": [1] + list(range(1, 12))}, {"scores": [-5, 0, 3, 15]},
            {"budget": [120, 45.0, 80, 0]}, {"blocked": ["wood"]},
        ]
        for change in diffs:
            for item_b in ("archer", "skirmisher"):
                with self.subTest(change=change, item_b=item_b), self.assertRaises(ValueError):
                    audit(make_run([make_order()], "w1"),
                          make_run([make_order(item=item_b, **change)], "w2"))
        for a, b in (
            (make_run([make_order(blocked=["a", "b"])], "w"),
             make_run([make_order(blocked=["b", "a"])], "w")),
            (make_run([make_order(blocked=["wood"], item="archer")], "w1"),
             make_run([make_order(blocked=["wood"], item="skirmisher")], "w2")),
            (make_run([], "w1"), make_run([], "w2")),
            (make_run([make_order()], "w1"), make_run([make_order()], "w2")),
            (make_run([], "w"), make_run([make_order()], "w")),
            (make_run([make_order()], "w"), make_run([make_order(), make_order(tick=20)], "w")),
        ):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                audit(a, b)

    def test_invalid_inputs_and_post_divergence_orders_rejected(self):
        good = make_run([make_order()], "w")
        bad_runs = [
            None, [], {"orders": []}, {"checksum": "w"},
            {"checksum": "", "orders": []}, {"checksum": "   ", "orders": []},
            {"checksum": 123, "orders": []}, {"checksum": "w", "orders": ()},
            {"checksum": "w", "orders": ["not-a-dict"]},
            make_run([make_order(tick=10), make_order(tick=10)], "w"),
            make_run([make_order(tick=10), make_order(tick=9)], "w"),
        ]
        for bad in bad_runs:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit(bad, good)
            with self.subTest(bad_rhs=bad), self.assertRaises(ValueError):
                audit(good, bad)

        bad_fields = [
            {"tick": -1}, {"tick": True}, {"tick": 10.0},
            {"actor": 0}, {"actor": -2}, {"actor": True}, {"actor": 1.0}, {"actor": None},
            {"target": 0}, {"target": -1}, {"target": False}, {"target": 2.0}, {"target": "1"},
            {"inputs": [0] * 11}, {"inputs": [0] * 13}, {"inputs": tuple(range(12))},
            {"inputs": [-1] + [0] * 11}, {"inputs": [True] + [0] * 11}, {"inputs": [0.0] + [0] * 11},
            {"scores": [0] * 3}, {"scores": [0] * 5}, {"scores": (0, 0, 0, 0)},
            {"scores": [False, 0, 0, 0]}, {"scores": [0.0, 0, 0, 0]},
            {"budget": [0] * 3}, {"budget": [0] * 5}, {"budget": (0, 0, 0, 0)},
            {"budget": [-1, 0, 0, 0]}, {"budget": [-0.1, 0, 0, 0]}, {"budget": [True, 0, 0, 0]},
            {"budget": ["0", 0, 0, 0]}, {"budget": [float("nan"), 0, 0, 0]},
            {"budget": [float("inf"), 0, 0, 0]}, {"budget": [float("-inf"), 0, 0, 0]},
            {"blocked": ("wood",)}, {"blocked": {"wood"}}, {"blocked": "wood"},
            {"blocked": ["wood", "wood"]}, {"blocked": [""]}, {"blocked": ["  "]}, {"blocked": [1]},
            {"item": "crossbowman"}, {"item": 4}, {"item": None},
        ]
        for bad in bad_fields:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit(make_run([make_order(**bad)], "w"), good)

        for key in ("tick", "actor", "target", "inputs", "scores", "budget", "blocked", "item"):
            row = make_order()
            del row[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                audit(make_run([row], "w"), good)

        a = make_run([make_order(tick=10, item="archer")], "w1")
        for tail in (
            make_order(tick=10, item="skirmisher"),
            make_order(tick=20, item="knight"),
            make_order(tick=20, budget=[float("nan"), 0, 0, 0]),
            make_order(tick=20, blocked=["dup", "dup"]),
        ):
            b = make_run([make_order(tick=10, item="skirmisher"), tail], "w2")
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                audit(a, b)


if __name__ == "__main__":
    unittest.main()

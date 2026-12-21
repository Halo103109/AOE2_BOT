from copy import deepcopy
import json
import unittest

from training.apprentice.model_pair import compare

TINY = 2 ** -20  # exactly representable, below the 1e-5 close margin


def model(b2=(0, 0, 0.5)):
    # mean 0, scale 1, w1 = I -> h = relu([a, b]); logits = [h0, h1, 0] + b2.
    return {
        "schema": "apprentice.mlp.v1",
        "topic": "scout",
        "features": ["a", "b"],
        "actions": ["hold", "raid", "wall"],
        "mean": [0, 0],
        "scale": [1, 1],
        "w1": [[1, 0], [0, 1]],
        "b1": [0, 0],
        "w2": [[1, 0], [0, 1], [0, 0]],
        "b2": list(b2),
    }


def row(group, a, b, legal, label=None):
    return {"topic": "scout", "group": group, "x": {"a": a, "b": b},
            "legal": list(legal), "label": label or legal[0]}


ALL = ["hold", "raid", "wall"]
# left logits = [relu a, relu b, 0.5]; right = [relu a, relu b + TINY, 1.5].
ROWS = [
    row("g1", 2, 1, ALL),                   # L [2,1,.5] hold | R [2,1+t,1.5] hold
    row("g1", 0, 3, ["hold", "wall"]),      # L wall .5 > 0   | R wall 1.5 > 0
    row("g2", 1, 1, ["hold", "raid"]),      # L tie 1=1 -> hold | R raid 1+t: tie split
    row("g2", -1, -1, ["raid"]),            # single menu: both raid, logit gap t
    row("g3", 1, 0, ["hold", "wall"]),      # L hold 1 > .5 | R wall 1.5 > 1: margin .5
]


def right():
    return model(b2=(0, TINY, 1.5))


class HandComputedTests(unittest.TestCase):
    def test_identical_models(self):
        got = compare(model(), model(), ROWS)
        self.assertTrue(got["identical"])
        self.assertEqual(set(got["max_param_diff"].values()), {0.0})
        self.assertEqual(got["max_legal_logit_diff"], 0.0)
        self.assertEqual((got["disagree_rows"], got["disagree_groups"]), (0, 0))
        self.assertEqual((got["rows"], got["groups"], got["single_legal_rows"]), (5, 3, 1))

    def test_int_and_float_or_signed_zero_count_as_identical(self):
        other = model()
        other["w1"] = [[1.0, -0.0], [0.0, 1.0]]
        self.assertTrue(compare(model(), other, ROWS)["identical"])

    def test_full_report_by_hand(self):
        got = compare(model(), right(), ROWS)
        self.assertEqual(got, {
            "schema": "apprentice.model_pair.v1", "topic": "scout", "hidden": 2,
            "rows": 5, "groups": 3, "identical": False,
            "max_param_diff": {"mean": 0.0, "scale": 0.0, "w1": 0.0, "b1": 0.0, "w2": 0.0, "b2": 1.0},
            "max_legal_logit_diff": 1.0,
            "disagree_rows": 2, "disagree_groups": 2, "close_margin": 1e-5,
            "close_disagreements": 1, "tie_disagreements": 1, "wide_disagreements": 1,
            "single_legal_rows": 1,
        })
        self.assertEqual(json.loads(json.dumps(got, allow_nan=False)), got)

    def test_groups_count_once_however_many_rows_disagree(self):
        rows = ROWS + [row("g3", 2, 0, ["hold", "wall"]), row("g4", 0, 1, ["raid", "wall"])]
        # g3 again: L hold 2 > .5 | R wall 1.5 < 2 -> agree. g4: L raid 1 > .5 | R wall 1.5 -> split.
        rows.append(row("g4", 1, 1, ["hold", "wall"]))  # L hold 1 > .5 | R wall 1.5 -> split
        got = compare(model(), right(), rows)
        self.assertEqual((got["rows"], got["groups"]), (8, 4))
        self.assertEqual((got["disagree_rows"], got["disagree_groups"]), (4, 3))
        self.assertEqual((got["close_disagreements"], got["wide_disagreements"]), (1, 3))

    def test_symmetric_counts(self):
        a, b = compare(model(), right(), ROWS), compare(right(), model(), ROWS)
        self.assertEqual(a, b)

    def test_logit_gap_only_on_legal_actions(self):
        # wall differs by 1.0 but is illegal; only raid's TINY gap is visible.
        got = compare(model(), right(), [row("g", 0, 0, ["hold", "raid"])])
        self.assertEqual(got["max_legal_logit_diff"], TINY)
        self.assertEqual(got["disagree_rows"], 1)  # L tie hold/raid at 0 -> hold; R raid
        self.assertEqual(got["tie_disagreements"], 1)

    def test_close_margin_boundary(self):
        # x = 0 -> h = 0 -> logits = b2 exactly.
        rows = [row("g", 0, 0, ["hold", "raid"])]
        for gap, close in ((1e-5, 1), (2e-5, 0)):
            got = compare(model((gap, 0, 0)), model((0, gap, 0)), rows)
            self.assertEqual((got["disagree_rows"], got["close_disagreements"],
                              got["tie_disagreements"], got["wide_disagreements"]),
                             (1, close, 0, 1 - close))

    def test_close_when_only_one_model_is_nearly_indifferent(self):
        rows = [row("g", 0, 0, ["hold", "raid"])]
        got = compare(model((TINY, 0, 0)), model((0, 1, 0)), rows)
        self.assertEqual((got["close_disagreements"], got["wide_disagreements"]), (1, 0))

    def test_single_legal_rows_never_disagree(self):
        rows = [row("g%d" % i, i, -i, [act]) for i, act in enumerate(ALL)]
        got = compare(model(), model((5, -5, 9)), rows)
        self.assertEqual((got["single_legal_rows"], got["disagree_rows"]), (3, 0))
        self.assertEqual(got["max_legal_logit_diff"], 8.5)  # wall: 9 vs .5

    def test_labels_do_not_change_the_report(self):
        relabelled = [dict(r, label=r["legal"][-1]) for r in ROWS]
        self.assertEqual(compare(model(), right(), relabelled), compare(model(), right(), ROWS))

    def test_inputs_left_untouched(self):
        left, other, rows = model(), right(), deepcopy(ROWS)
        compare(left, other, rows)
        self.assertEqual((left, other, rows), (model(), right(), ROWS))


class RejectionTests(unittest.TestCase):
    def bad_pair(self, mutate, error=ValueError):
        other = model()
        mutate(other)
        with self.assertRaises(error):
            compare(model(), other, ROWS)
        with self.assertRaises(error):
            compare(other, model(), ROWS)

    def test_hidden_size_differs(self):
        def grow(m):
            m["w1"].append([0, 0])
            m["b1"].append(0)
            for r in m["w2"]:
                r.append(0)
        grow_model = model()
        grow(grow_model)
        self.assertEqual(compare(grow_model, deepcopy(grow_model), ROWS)["hidden"], 3)
        self.bad_pair(grow)

    def test_metadata_mismatch(self):
        self.bad_pair(lambda m: m.update(topic="raid"))
        self.bad_pair(lambda m: m.update(features=["b", "a"]))
        self.bad_pair(lambda m: m.update(actions=["raid", "hold", "wall"]))

    def test_invalid_or_non_finite_models(self):
        self.bad_pair(lambda m: m["w1"][0].__setitem__(0, float("nan")))
        self.bad_pair(lambda m: m["b2"].__setitem__(0, float("inf")))
        self.bad_pair(lambda m: m["mean"].__setitem__(0, True), TypeError)
        self.bad_pair(lambda m: m["scale"].__setitem__(0, 0))
        self.bad_pair(lambda m: m.update(extra=1))
        self.bad_pair(lambda m: m.update(schema="apprentice.mlp.v2"))
        self.bad_pair(lambda m: m["w2"].pop())
        with self.assertRaises(TypeError):
            compare(model(), [model()], ROWS)

    def test_parameter_and_logit_overflow(self):
        with self.assertRaises(OverflowError):
            compare(model((1e308, 0, 0)), model((-1e308, 0, 0)), ROWS)
        huge = model()
        huge["w2"][0] = [1e308, 0]
        with self.assertRaises(OverflowError):  # 2 * 1e308 in the logit itself
            compare(huge, deepcopy(huge), [row("g", 2, 0, ALL)])

    def test_bad_row_lists(self):
        with self.assertRaises(TypeError):
            compare(model(), model(), tuple(ROWS))
        with self.assertRaises(ValueError):
            compare(model(), model(), [])

    def test_bad_rows(self):
        cases = [
            ("not a dict", TypeError),
            ({k: v for k, v in ROWS[0].items() if k != "label"}, ValueError),
            (dict(ROWS[0], seed=1), ValueError),
            (dict(ROWS[0], topic="raid"), ValueError),
            (dict(ROWS[0], group=""), ValueError),
            (dict(ROWS[0], group=3), ValueError),
            (dict(ROWS[0], legal=("hold",), label="hold"), TypeError),
            (dict(ROWS[0], legal=[], label="hold"), ValueError),
            (dict(ROWS[0], legal=["hold", "hold"]), ValueError),
            (dict(ROWS[0], legal=["hold", "dance"]), ValueError),
            (dict(ROWS[0], legal=["hold", ""]), ValueError),
            (dict(ROWS[0], label="dance"), ValueError),
            (dict(ROWS[0], label=None), ValueError),
            (dict(ROWS[0], x={"a": 1.0, "b": 0}), TypeError),
            (dict(ROWS[0], x={"a": True, "b": 0}), TypeError),
            (dict(ROWS[0], x={"a": 1}), ValueError),
            (dict(ROWS[0], x={"a": 1, "b": 0, "map": 2}), ValueError),
            (dict(ROWS[0], x=[1, 0]), TypeError),
        ]
        for bad, error in cases:
            with self.subTest(bad=bad), self.assertRaises(error):
                compare(model(), model(), ROWS[:3] + [bad])


if __name__ == "__main__":
    unittest.main()

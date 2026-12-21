from copy import deepcopy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.apprentice import batch_data as bd


def point(group, n, label="a"):
    return dict(topic="topic", group=group, x={"n": n, "fixed": 5}, legal=["a", "b"], label=label)


class Preparation(unittest.TestCase):
    def test_plan_is_bound_to_accepted_receipts(self):
        import json
        plan = bd.plan()
        root = bd.HERE / "experiments"
        camp = json.loads((root / "apprentice-economy-v1.json").read_bytes())["camp"]
        battle = json.loads((root / "apprentice-battle-v2.json").read_bytes())
        for key, obj in [("camp", camp), ("battle", battle)]:
            self.assertEqual(plan["development"][key],
                             {s: obj["splits"][s]["sha256"] for s in bd.PANELS})
        self.assertEqual(len(plan["topics"])*len(plan["seeds"]), 15)

    def test_only_hashed_development_inputs(self):
        with TemporaryDirectory() as name:
            cfg = bd.plan()
            for split in ("final", "../train", "audit"):
                with self.assertRaisesRegex(ValueError, "only development"):
                    bd.development(name, "camp", split, cfg)
            Path(name, "train.json").write_text("[]", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                bd.development(name, "camp", "train", cfg)

    def test_fit_statistics_use_training_only(self):
        train = [point("x", 0), point("y", 2, "b")]
        dev = [point("z", 5)]
        p = bd.pack_topic(train, dev)
        self.assertEqual(p["features"], ["n"])
        self.assertEqual(p["mean"], [1])
        self.assertEqual(p["scale"], [1])
        self.assertEqual(p["train"]["mask"], [3, 3])
        self.assertEqual(p["train"]["y"], [0, 1])
        self.assertEqual(p["validation"]["x"], [[5]])
        q = bd.pack_topic(train, [point("other", 999, "b")])
        self.assertEqual({**q, "validation": None}, {**p, "validation": None})
        for invalid in ([], [point("x", 3)], [dict(dev[0], label="z")],
                        [dict(dev[0], legal=["a", "z"])], [dict(dev[0], x={"n": 4})]):
            with self.assertRaises(ValueError):
                bd.pack_topic(train, invalid)

    def test_missing_distances_are_distinct_from_zero(self):
        x = dict(defense_fire_margin_ct=99999, worker_path_margin=-27, self_hp=99,
                 enemy_eco_dist_ct=0, eco_path_in_fire=-1, worker_spear_gap=99999)
        original = deepcopy(x)
        y = bd.expand(x, ["guard"], ["guard", "keep"])
        self.assertEqual(original, x)
        self.assertEqual(y["defense_fire_margin_ct"], 0)
        self.assertEqual(y["worker_path_margin"], -27)
        for name in ("defense_fire_margin_ct", "eco_path_in_fire", "worker_spear_gap"):
            self.assertEqual(y["missing_"+name], 1)
        self.assertEqual(y["missing_enemy_eco_dist_ct"], 0)
        self.assertEqual((y["can_guard"], y["can_keep"]), (1, 0))

    def test_equal_layout_weight_with_rare_label_preference(self):
        w = bd.probabilities(dict(groups=[0, 0, 0, 1], y=[0, 0, 1, 0]), 1.2)
        self.assertAlmostEqual(sum(w[:3]), .5)
        self.assertAlmostEqual(w[3], .5)
        self.assertAlmostEqual(w[2]/w[0], 1.2)

    def test_selection_and_illegal_output(self):
        p = dict(groups=[0, 1, 1, 1], y=[1, 0, 0, 0], mask=[3, 3, 3, 3])
        report = bd.scores(p, [0]*4, [0.5]*4, 2)
        self.assertEqual(report["objective"], .75)
        self.assertEqual(report["all_recall"], .5)
        self.assertEqual(report["qualified"], 1)
        self.assertGreater(bd.rank(dict(report, step=5, seed=17)), bd.rank(dict(report, step=10, seed=1)))
        for preds, losses in [([2]*4, [0.]*4), ([1]*4, [math.nan]*4), ([0]*3, [0.]*4)]:
            with self.assertRaises(ValueError):
                bd.scores(p, preds, losses, 1)

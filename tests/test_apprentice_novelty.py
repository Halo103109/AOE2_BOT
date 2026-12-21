"""Synthetic tests for training/apprentice/novelty.py; no IO or archive reads."""
from __future__ import annotations

from copy import deepcopy
import json
from random import Random
import unittest

from training.apprentice import metrics
from training.apprentice.novelty import compare


def row(group, label, legal=("hold", "push", "raid"), topic="tempo", **x):
    return dict(topic=topic, group=group, x=x or {"food": 1, "wood": 2},
                legal=list(legal), label=label)


class NoveltyTests(unittest.TestCase):
    def test_hand_counted_split_and_observation_invariance(self):
        train = [
            row("t1", "hold", food=1, wood=2),
            row("t1", "push", food=1, wood=2),  # duplicate obs, different label
            row("t2", "push", legal=("hold", "push"), food=3, wood=0),
        ]
        # Seen: r0 (reordered x keys), r1 (same-group dup), r2 (other group).
        # Novel: r3 (reordered legal), r4 & r5 (unseen x across two groups).
        rows = [
            dict(topic="tempo", group="e1", x={"wood": 2, "food": 1},
                 legal=["hold", "push", "raid"], label="hold"),
            row("e1", "push", food=1, wood=2),
            row("e2", "raid", food=1, wood=2),
            row("e1", "hold", legal=("push", "hold"), food=3, wood=0),
            row("e1", "push", food=9, wood=0),
            row("e2", "raid", food=8, wood=1),
        ]
        pred = ["hold", metrics.ILLEGAL, "raid", "hold", "hold", "raid"]
        base = ["hold", "push", "hold", "", "push", "fly"]
        orig = (deepcopy(train), deepcopy(rows), list(pred), list(base))
        out = compare(train, rows, pred, base)

        self.assertEqual((train, rows, pred, base), orig)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        self.assertIn("not evidence", out["scope"])
        self.assertEqual((out["topic"], out["features"]), ("tempo", ["food", "wood"]))
        self.assertEqual((out["train_samples"], out["train_groups"], out["train_observations"]), (3, 2, 2))
        self.assertEqual((out["samples"], out["groups"], out["novel_share"], out["seen_share"]), (6, 2, 0.5, 0.5))

        # Seen: e1 1/2 (1 illegal) vs 2/2, e2 1/1 vs 0/1 -> gacc 0.75 vs 0.5, macro 2/3 vs 2/3.
        self.assertEqual(out["seen"], dict(
            samples=3, groups=2, delta=dict(group_accuracy=0.25, macro_recall=0.0),
            candidate=dict(group_accuracy=0.75, macro_recall=0.666667, illegal=1),
            baseline=dict(group_accuracy=0.5, macro_recall=0.666667, illegal=0),
        ))
        # Novel: e1 1/2 vs 1/2 (1 illegal ""), e2 1/1 vs 0/1 (1 illegal "fly").
        self.assertEqual(out["novel"], dict(
            samples=3, groups=2, delta=dict(group_accuracy=0.5, macro_recall=0.333333),
            candidate=dict(group_accuracy=0.75, macro_recall=0.666667, illegal=0),
            baseline=dict(group_accuracy=0.25, macro_recall=0.333333, illegal=2),
        ))
        alt = [dict(r, group="alt_" + r["group"],
                    label=r["legal"][(r["legal"].index(r["label"]) + 1) % len(r["legal"])])
               for r in train]
        self.assertEqual(compare(alt, rows, pred, base), out)

    def test_empty_subsets_report_none_metrics(self):
        empty = dict(samples=0, groups=0,
                     candidate=dict(group_accuracy=None, macro_recall=None, illegal=0),
                     baseline=dict(group_accuracy=None, macro_recall=None, illegal=0),
                     delta=dict(group_accuracy=None, macro_recall=None))
        train = [row("t1", "hold", food=1, wood=2)]
        all_seen = compare(train, [row("e1", "push", food=1, wood=2)], ["push"], ["hold"])
        all_novel = compare(train, [row("e1", "push", food=2, wood=2)], ["push"], ["hold"])
        self.assertEqual((all_seen["novel"], all_seen["seen"]["samples"]), (empty, 1))
        self.assertEqual((all_novel["seen"], all_novel["novel"]["samples"]), (empty, 1))
        json.dumps((all_seen, all_novel), allow_nan=False)

    def test_rejects_mixed_topic_group_leak_and_malformed_input(self):
        tr, ev = [row("t1", "hold"), row("t2", "push")], [row("e1", "hold"), row("e2", "push")]
        p2 = ["hold", "push"]
        bad_row = {k: v for k, v in row("t1", "hold").items() if k != "label"}
        cases = {
            "empty train": ([], ev, p2, p2),
            "non-list train": (tuple(tr), ev, p2, p2),
            "empty rows": (tr, [], [], []),
            "pred len": (tr, ev, ["hold"], p2),
            "non-str pred": (tr, ev, ["hold", None], p2),
            "mixed topic cross": ([row("t1", "hold", topic="raid")], ev, p2, p2),
            "mixed topic train": ([row("t1", "hold"), row("t2", "hold", topic="raid")], ev, p2, p2),
            "feature mismatch": ([row("t1", "hold", food=1)], ev, p2, p2),
            "empty x": ([dict(row("t1", "hold"), x={})], [dict(row("e1", "hold"), x={})], ["hold"], ["hold"]),
            "group leak": (tr, [row("t2", "hold"), row("e2", "push")], p2, p2),
            "bad train key": ([bad_row], ev, p2, p2),
            "bad train label": ([row("t1", "fly")], ev, p2, p2),
            "dup train legal": ([row("t1", "hold", legal=("hold", "hold"))], ev, p2, p2),
            "bool train x": ([row("t1", "hold", food=True, wood=1)], ev, p2, p2),
            "forbidden x": ([row("t1", "hold", map_id=1, wood=1)], [row("e1", "hold", map_id=2, wood=1)], ["hold"], ["hold"]),
            "sentinel legal": ([row("t1", metrics.ILLEGAL, legal=(metrics.ILLEGAL,))], ev, p2, p2),
        }
        for name, args in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                compare(*args)

    def test_seeds_match_metrics_and_preserve_symmetries(self):
        actions = ("hold", "push", "raid", "wall")
        for seed in range(8):
            rng = Random(seed)
            pool = [(rng.randint(-1, 2), rng.randint(0, 1), tuple(rng.sample(actions, rng.randint(2, 4))))
                    for _ in range(10)]
            train = [row(f"t{g}", rng.choice(leg), leg, a=a, b=b)
                     for g in range(4) for _ in range(rng.randint(2, 5)) for a, b, leg in (rng.choice(pool[:6]),)]
            rows = [row(f"e{g}", rng.choice(leg), leg, a=a, b=b)
                    for g in range(5) for _ in range(rng.randint(2, 6)) for a, b, leg in (rng.choice(pool),)]
            pred = [r["label"] if rng.random() < 0.65 else rng.choice(r["legal"] + ["fly"]) for r in rows]
            base = [rng.choice(r["legal"] + ["fly", ""]) for r in rows]
            out = compare(train, rows, pred, base)

            order = list(range(len(rows)))
            rng.shuffle(order)
            train_alt = [dict(r, x=dict(reversed(list(r["x"].items()))),
                              label=r["legal"][(r["legal"].index(r["label"]) + 1) % len(r["legal"])])
                         for r in reversed(train)]
            self.assertEqual(compare(train_alt, [rows[i] for i in order],
                                     [pred[i] for i in order], [base[i] for i in order]), out)
            self.assertEqual(compare([dict(r, x={k: -v for k, v in r["x"].items()}) for r in train],
                                     [dict(r, x={k: -v for k, v in r["x"].items()}) for r in rows],
                                     pred, base), out)

            swap = compare(train, rows, base, pred)
            seen_obs = {(r["x"]["a"], r["x"]["b"], tuple(r["legal"])) for r in train}
            for key, want_seen in (("novel", False), ("seen", True)):
                a, b = out[key], swap[key]
                self.assertEqual((a["candidate"], a["baseline"]), (b["baseline"], b["candidate"]))
                idx = [i for i, r in enumerate(rows)
                       if ((r["x"]["a"], r["x"]["b"], tuple(r["legal"])) in seen_obs) is want_seen]
                self.assertEqual(a["samples"], len(idx))
                if idx:
                    self.assertEqual((a["delta"]["group_accuracy"], a["delta"]["macro_recall"]),
                                     (-b["delta"]["group_accuracy"], -b["delta"]["macro_recall"]))
                    ref = metrics.compare([rows[i] for i in idx], [pred[i] for i in idx],
                                          [base[i] for i in idx], draws=1)["all"]
                    self.assertEqual(a["groups"], ref["groups"])
                    for side in ("candidate", "baseline"):
                        self.assertEqual(a[side], dict(group_accuracy=ref["paired"][f"{side}_group_accuracy"],
                                                       macro_recall=ref[side]["macro_recall"],
                                                       illegal=ref[side]["illegal"]))
                    self.assertEqual(a["delta"], dict(group_accuracy=ref["paired"]["group_accuracy_delta"],
                                                      macro_recall=ref["paired"]["macro_recall_delta"]))


if __name__ == "__main__":
    unittest.main()

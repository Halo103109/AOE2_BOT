import ast
import copy
import json
import unittest
from pathlib import Path

from tools import bridge_actions as ba
from tools.xs_inputs import LEGAL_GOALS

ROOT = Path(__file__).resolve().parents[1]


def layout(topic, names=None):
    """Synthetic layout shaped like tools.xs_bridge.describe output."""
    names = ba.ACTIONS[topic] if names is None else names
    return dict(topic=topic, features=[], raw_inputs=[],
                actions=[dict(goal=LEGAL_GOALS + j, name=n) for j, n in enumerate(names)])


class Classify(unittest.TestCase):
    def test_every_action_has_one_allowed_kind(self):
        expected = {"keep": "defer", "guard": "defer", "none": "defer", "delayed": "defer",
                    "immediate": "site", "withdraw": "home", "flank": "point"}
        for topic, names in ba.ACTIONS.items():
            for name in names:
                kind = ba.classify(topic, name)
                self.assertIn(kind, ba.KINDS)
                self.assertEqual(kind, "object" if name.startswith("attack_") else expected[name])

    def test_action_counts_match_published_networks(self):
        data = json.loads((ROOT / "experiments/teachers/ab-xs-networks-062.json").read_text())
        for topic, net in data["networks"].items():
            self.assertEqual(net["actions"], len(ba.ACTIONS[topic]), topic)
            splits = net["splits"]
            splits = ast.literal_eval(splits) if isinstance(splits, str) else splits
            for split in splits.values():
                for name in split["choices"]:
                    ba.classify(topic, name)

    def test_unknown_pairs(self):
        for topic, action in [("naval", "attack_cavalry"), ("E03", "keep"), ("cavalry", "flank"),
                              ("siege", "attack_defense"), ("land", "keep"), ("E03", ""),
                              (None, "keep"), ("naval", None), ("Naval", "keep")]:
            with self.assertRaises(ValueError, msg=(topic, action)):
                ba.classify(topic, action)


class Plan(unittest.TestCase):
    def test_full_layouts_in_input_order(self):
        for topic, names in ba.ACTIONS.items():
            order = list(reversed(names))
            rows = ba.plan(layout(topic, order))
            self.assertEqual([r["action"] for r in rows], order)
            self.assertEqual([r["index"] for r in rows], list(range(len(order))))
            self.assertEqual([r["mask"] for r in rows],
                             [LEGAL_GOALS + j for j in range(len(order))])
            self.assertEqual([r["kind"] for r in rows], [ba.classify(topic, n) for n in order])
            self.assertTrue(all(set(r) == {"index", "action", "kind", "mask"} for r in rows))

    def test_naval_rows(self):
        rows = ba.plan(layout("naval"))
        self.assertEqual(rows[4], dict(index=4, action="flank", kind="point", mask=12604))
        self.assertEqual(rows[7], dict(index=7, action="withdraw", kind="home", mask=12607))

    def test_input_is_not_modified(self):
        src = layout("E04")
        before = copy.deepcopy(src)
        ba.plan(src)
        self.assertEqual(src, before)

    def test_rejects_bad_types(self):
        for bad in [None, [], "E03"]:
            with self.assertRaises(TypeError):
                ba.plan(bad)
        for row in [None, "none", dict(name="none"), dict(name="none", goal="12600"),
                    dict(name="none", goal=True), dict(name=1, goal=12600)]:
            src = layout("E03")
            src["actions"][0] = row
            with self.assertRaises(TypeError, msg=row):
                ba.plan(src)

    def test_rejects_bad_topic_or_empty(self):
        for src in [dict(actions=layout("E03")["actions"]), {**layout("E03"), "topic": "E05"},
                    {**layout("E03"), "topic": 3}, layout("E03", []),
                    {**layout("E03"), "actions": None}, {**layout("E03"), "actions": ()}]:
            with self.assertRaises(ValueError, msg=src):
                ba.plan(src)

    def test_rejects_duplicate_missing_or_extra(self):
        cases = [layout("E03", ["none", "none", "immediate", "delayed"]),
                 layout("E03", ["none", "immediate"]),
                 layout("E03", ["none", "immediate", "delayed", "keep"]),
                 layout("cavalry", ba.ACTIONS["siege"]),
                 layout("naval", ba.ACTIONS["naval"][:-1])]
        for src in cases:
            with self.assertRaises(ValueError, msg=src):
                ba.plan(src)

    def test_rejects_wrong_index(self):
        for change in [{"goal": 12601}, {"goal": 0}, {"goal": 12700}]:
            src = layout("siege")
            src["actions"][0].update(change)
            with self.assertRaises(ValueError, msg=change):
                ba.plan(src)
        src = layout("siege")
        src["actions"][2], src["actions"][3] = src["actions"][3], src["actions"][2]
        with self.assertRaises(ValueError):
            ba.plan(src)


if __name__ == "__main__":
    unittest.main()

"""LAB-02 three-block decision tree against an independent step-by-step replay.

Synthetic layouts only (not in the study plan or the search panel); no training,
research layouts or blind evaluation.
"""
from __future__ import annotations

from copy import deepcopy
from itertools import product
import unittest
from unittest.mock import patch

from sim import Rules
from training.tactical_clone import battle, frozen_policy as fp
from training.tactical_clone.battle import Layout
from training.tactical_clone.tactics import actors, vector
from training.knight_search import tree

PLAN = fp.study()
RULES = Rules.load()
ROLES = PLAN["roles"]
NEAR = Layout("syn-near", 866910, 6.125, 2.875, 3.125, 1.75, .75, 0, 8)
FAR = Layout("syn-far", 912345, 11.0, -3.0, 3.5, 2.25, -1.0, 2, 4)
KEYS = set(battle.outcome(battle.setup(PLAN, RULES, NEAR, 1, ("none", "none"), False)[0],
                          ROLES)) | set(tree.EXTRA)


def direct(layout, riders, condition, reverse, intents, blocks):
    """Replay one root-to-leaf path in a fresh world without forks or tree code."""
    plan = deepcopy(PLAN)
    plan["timing"]["horizon_s"] = sum(blocks) * plan["timing"]["decision_s"]
    w, pair = battle.setup(plan, RULES, layout, riders, condition, reverse)
    previous, xs, decisions, withdrawals = None, [], 0, 0

    def alive():
        return w.outcome is None and actors(w.observe(pair.player), ROLES)

    for action, length in zip(intents, blocks):
        xs.append(vector(w.observe(pair.player), previous, ROLES) if alive() else None)
        for _ in range(length):
            if not alive():
                break
            v = w.observe(pair.player)
            previous = sum(u.hp for u in actors(v, ROLES))
            battle.advance(w, pair, plan, v, action)
            decisions += 1
            withdrawals += action == "withdraw"
    result = battle.outcome(w, ROLES)
    accepted = [e["owner"] for e in w.events if e["event"] == "accepted"]
    assert w.counts["rejected"] == 0
    result.update(orders=accepted.count(pair.player), decisions=decisions,
                  withdrawals=withdrawals, all_withdraw=int(withdrawals == decisions > 0),
                  final_tick=w.tick)
    return xs, result


class DecisionTree(unittest.TestCase):
    def assertMatchesDirect(self, layout, riders, condition, reverse, blocks=(3, 3, 4)):
        got = tree.build(PLAN, RULES, layout, riders, condition, reverse, blocks)
        self.assertEqual(set(got), {"nodes", "leaves"})
        self.assertEqual((len(got["nodes"]), len(got["leaves"])), (13, 27))
        for a, b, c in product(range(3), repeat=3):
            intents = [fp.ACTIONS[i] for i in (a, b, c)]
            xs, leaf = direct(layout, riders, condition, reverse, intents, blocks)
            with self.subTest(layout=layout.id, condition=condition, reverse=reverse,
                              path=intents):
                self.assertEqual(set(got["leaves"][9*a + 3*b + c]), KEYS)
                self.assertEqual(got["leaves"][9*a + 3*b + c], leaf)
                self.assertEqual([got["nodes"][i] for i in (0, 1 + a, 4 + 3*a + b)], xs)
        return got

    def test_every_leaf_matches_direct_replay_in_both_seats(self):
        for layout, riders, condition in ((NEAR, 1, ("light", "empty")),
                                          (FAR, 2, ("heavy", "crew"))):
            self.assertEqual(fp.layout_split(layout.id, PLAN), "unregistered")
            forward = self.assertMatchesDirect(layout, riders, condition, False)
            mirror = self.assertMatchesDirect(layout, riders, condition, True)
            self.assertEqual(forward, mirror)
            self.assertEqual(len({str(x) for x in forward["leaves"]}) > 1, True)
            self.assertEqual(forward["leaves"][26]["all_withdraw"], 1)
            self.assertEqual(forward["leaves"][26]["withdrawals"], 10)
            self.assertEqual(sum(x["all_withdraw"] for x in forward["leaves"]), 1)

    def test_stops_once_riders_are_gone(self):
        calls = []

        def spy(w, pair, plan, view, action):
            self.assertIsNone(w.outcome)
            self.assertTrue(actors(view, ROLES))
            calls.append(action)
            return battle.advance(w, pair, plan, view, action)

        with patch.object(tree, "advance", spy):
            got = self.assertMatchesDirect(NEAR, 1, ("heavy", "crew"), False)
        self.assertIsNone(got["nodes"][1])  # the lone rider dies inside the front block
        self.assertEqual(got["nodes"][4:7], [None] * 3)
        first = got["leaves"][0]
        self.assertEqual(first["rider_deaths"], 1)
        self.assertLess(first["decisions"], 3)
        self.assertEqual(got["leaves"][:9], [first] * 9)
        self.assertLess(len(calls), 3*3 + 9*3 + 27*4)
        self.assertEqual(calls.count("front") >= first["decisions"], True)

    def test_variable_blocks_and_temporary_horizon(self):
        seen, original = [], deepcopy(PLAN)

        def capture(plan, *args):
            seen.append(plan["timing"]["horizon_s"])
            return battle.setup(plan, *args)

        with patch.object(tree, "setup", capture):
            got = self.assertMatchesDirect(FAR, 1, ("none", "crew"), False, (1, 2, 1))
        self.assertEqual(seen, [8])
        self.assertEqual(PLAN, original)
        last = got["leaves"][26]
        self.assertEqual((last["decisions"], last["withdrawals"], last["final_tick"]),
                         (4, 4, 4 * 2 * PLAN["timing"]["hz"]))
        self.assertTrue(all(x["final_tick"] <= 32 for x in got["leaves"]))

    def test_hidden_crew_is_not_in_the_root_features(self):
        empty = tree.build(PLAN, RULES, NEAR, 1, ("none", "empty"), False, (1, 1, 1))
        crew = tree.build(PLAN, RULES, NEAR, 1, ("none", "crew"), False, (1, 1, 1))
        self.assertEqual(empty["nodes"][0], crew["nodes"][0])
        self.assertEqual(empty["nodes"][0]["recent_loss"], 0)

    def test_rejects_illegal_configurations(self):
        bad = [dict(blocks=b) for b in ((3, 3), (3, 3, 4, 1), (0, 3, 4), (3, -1, 4),
                                        (3, 3, 4.0), (True, 3, 4), "334", None)]
        bad += [dict(condition=c) for c in (("none",), ("wall", "none"), ("none", "full"),
                                            "none", ("none", "none", "none"))]
        bad += [dict(riders=r) for r in (0, -1, 1.0, True)]
        bad += [dict(layout=list(NEAR.__dict__.values())), dict(reverse=1)]
        plan = deepcopy(PLAN)
        plan["actions"] = ["raid", "front", "withdraw"]
        bad.append(dict(plan=plan))
        with patch.object(tree, "setup", side_effect=AssertionError("setup ran")):
            for change in bad:
                args = dict(plan=PLAN, rules=RULES, layout=NEAR, riders=1,
                            condition=("none", "none"), reverse=False, blocks=(3, 3, 4))
                args.update(change)
                with self.subTest(change=change), self.assertRaises((ValueError, TypeError)):
                    tree.build(**args)

    def test_rejected_command_is_reported(self):
        real = battle.advance

        def drop(w, pair, plan, view, action):
            moves, replies = real(w, pair, plan, view, action)
            w.counts["rejected"] += 1
            return moves, replies

        with patch.object(tree, "advance", drop), self.assertRaisesRegex(ValueError, "receipts"):
            tree.build(PLAN, RULES, NEAR, 1, ("none", "none"), False, (1, 1, 1))

        def hide(w, pair, plan, view, action):
            moves, replies = real(w, pair, plan, view, action)
            return moves + moves[:1], replies

        with patch.object(tree, "advance", hide), self.assertRaisesRegex(ValueError, "receipts"):
            tree.build(PLAN, RULES, NEAR, 1, ("none", "none"), False, (1, 1, 1))


if __name__ == "__main__":
    unittest.main()

"""Synthetic multi-step rollout tests for training.tactical_clone.search_rollout.

Uses only unregistered synthetic micro-layouts and offline standard-library code.
Never runs formal training, never loads sealed weights, and never evaluates holdout.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
from random import Random
import tempfile
import unittest
from unittest.mock import patch

from sim import Rules
from training.tactical_clone import archive, battle, frozen_policy as fp, search_rollout as sr
from training.tactical_clone.learner import fit
from training.tactical_clone.tactics import actors, decide

PLAN = fp.study()
RULES = Rules.load()
OUTCOME_KEYS = (
    "utility", "own_loss", "enemy_loss", "rider_hp", "rider_deaths",
    "worker_kills", "worker_damage", "spear_damage", "tc_received",
    "tc_inflicted", "swings", "never_fired",
)
EXTRA_METRIC_KEYS = ("orders", "decisions", "withdrawals", "all_withdraw", "final_tick")

# Unregistered synthetic micro-layouts (distinct IDs, seeds, and geometries from study plan).
SYNTH_CLOSE = battle.Layout("s1", 910101, 6.125, 2.875, 3.125, 1.75, 0.75, 0, 8)
SYNTH_OFFSET = battle.Layout("s2", 910102, 7.25, -2.5, 2.875, 1.625, 0.5, 2, 9)
SYNTH_NO_CONTACT = battle.Layout("s3", 910103, 18.0, 2.25, 9.5, 11.0, 0.5, 0, 8)
SYNTH_MID = battle.Layout("s4", 910104, 10.5, -3.25, 3.5, 2.0, -0.75, 2, 10)


def _const(action):
    return lambda _x: action


def _switching(x):
    if x["recent_loss"] > 0 or x["spears"] >= 2 or x["tc_range"] < 24:
        return "withdraw"
    return "raid" if x["workers"] else "front"


class RolloutContract(unittest.TestCase):
    def test_synthetic_layouts_are_unregistered(self):
        for layout in (SYNTH_CLOSE, SYNTH_OFFSET, SYNTH_NO_CONTACT, SYNTH_MID):
            row = [
                layout.id, layout.seed, layout.tc_distance, layout.lane_offset,
                layout.villager_gap, layout.spear_gap_x, layout.spear_offset_y,
                layout.run_delay_s, layout.crew,
            ]
            self.assertEqual(fp.layout_split(row, PLAN), "unregistered")

    def test_multi_step_json_isolation_and_horizon_without_mutating_plan(self):
        plan_before = deepcopy(PLAN)
        seen = []

        def spy(x):
            self.assertEqual(set(x), set(PLAN["features"]))
            for hidden in ("seed", "tick", "step", "outcome", "pos", "reverse", "crew",
                           "garrison", "owner", "world", "events"):
                self.assertNotIn(hidden, x)
            seen.append(dict(x))
            action = _switching(x)
            # Mutating the dict handed to choose must not corrupt recorded steps.
            x["riders"] = 999
            x["leaked"] = 1
            return action

        res = sr.play(PLAN, RULES, SYNTH_OFFSET, 2, ("light", "none"), False, spy, horizon_s=10)
        self.assertEqual(PLAN, plan_before)
        self.assertEqual(set(res), {"steps", "metrics", "events"})
        self.assertEqual(len(res["steps"]), 5)
        self.assertEqual(len(seen), 5)
        for i, step in enumerate(res["steps"]):
            self.assertEqual(set(step), {"tick", "x", "action", "orders"})
            self.assertEqual(step["tick"], i * PLAN["timing"]["decision_s"] * PLAN["timing"]["hz"])
            self.assertEqual(step["x"], seen[i])
            self.assertIn(step["action"], fp.ACTIONS)
            self.assertIs(type(step["orders"]), int)
            self.assertGreaterEqual(step["orders"], 0)

        m = res["metrics"]
        self.assertEqual(set(m), set(OUTCOME_KEYS) | set(EXTRA_METRIC_KEYS))
        self.assertEqual(m["decisions"], 5)
        self.assertEqual(m["orders"], sum(s["orders"] for s in res["steps"]))
        self.assertEqual(m["withdrawals"], sum(s["action"] == "withdraw" for s in res["steps"]))
        self.assertIn(m["all_withdraw"], (0, 1))
        self.assertEqual(m["all_withdraw"], 0)
        self.assertEqual(m["final_tick"], 40)

        ev = res["events"]
        self.assertEqual(set(ev), {"total", "counts", "digest"})
        self.assertEqual(ev["total"], sum(ev["counts"].values()))
        self.assertEqual(ev["counts"].get("rejected", 0), 0)
        self.assertGreaterEqual(ev["counts"].get("accepted", 0), m["orders"])
        self.assertEqual(len(ev["digest"]), 64)

        # Strict JSON round-trip and exact determinism.
        raw = json.dumps(res, allow_nan=False)
        self.assertEqual(json.loads(raw), res)
        again = sr.play(PLAN, RULES, SYNTH_OFFSET, 2, ("light", "none"), False, _switching,
                        horizon_s=10)
        self.assertEqual(again, res)

        # Shortening and extending horizon_s by multiples of decision_s never mutates plan.
        short = sr.play(PLAN, RULES, SYNTH_CLOSE, 1, ("none", "none"), False,
                        _const("withdraw"), horizon_s=4)
        long = sr.play(PLAN, RULES, SYNTH_CLOSE, 1, ("none", "none"), False,
                       _const("withdraw"), horizon_s=24)
        self.assertEqual(PLAN, plan_before)
        self.assertEqual(short["metrics"]["decisions"], 2)
        self.assertEqual(short["metrics"]["final_tick"], 16)
        self.assertEqual(short["metrics"]["all_withdraw"], 1)
        self.assertEqual(long["metrics"]["decisions"], 12)
        self.assertEqual(long["metrics"]["final_tick"], 96)
        self.assertEqual(long["metrics"]["all_withdraw"], 1)

    def test_no_visible_targets_and_post_kill_empty_view(self):
        front = sr.play(PLAN, RULES, SYNTH_NO_CONTACT, 1, ("none", "none"), False,
                        _const("front"), horizon_s=6)
        raid = sr.play(PLAN, RULES, SYNTH_NO_CONTACT, 1, ("none", "none"), False,
                       _const("raid"), horizon_s=6)
        retreat = sr.play(PLAN, RULES, SYNTH_NO_CONTACT, 1, ("none", "none"), False,
                          _const("withdraw"), horizon_s=6)

        x0 = front["steps"][0]["x"]
        self.assertEqual(x0["workers"], 0)
        self.assertEqual(x0["spears"], 0)
        self.assertEqual(x0["worker_range"], fp.FAR)
        self.assertEqual(x0["spear_range"], fp.FAR)
        self.assertEqual(x0["tc_range"], fp.FAR)
        self.assertEqual(x0["worker_hp"], 0)
        # Without visible targets, front and raid execute the identical lane move.
        self.assertEqual(front["metrics"], raid["metrics"])
        self.assertEqual(front["events"], raid["events"])
        self.assertEqual([s["x"] for s in front["steps"]], [s["x"] for s in raid["steps"]])
        self.assertEqual(retreat["metrics"]["utility"], 0.0)
        self.assertEqual(retreat["metrics"]["never_fired"], 1)
        self.assertEqual(retreat["metrics"]["all_withdraw"], 1)

        # After killing the lone villager, rollout continues through empty-target steps.
        clear = sr.play(PLAN, RULES, SYNTH_CLOSE, 1, ("none", "none"), False,
                        _const("raid"), horizon_s=16)
        self.assertEqual(clear["metrics"]["worker_kills"], 1)
        self.assertEqual(clear["metrics"]["decisions"], 8)
        self.assertEqual(clear["metrics"]["final_tick"], 64)
        self.assertTrue(any(s["x"]["workers"] == 0 and s["x"]["worker_range"] == fp.FAR
                            for s in clear["steps"][1:]))

    def test_sustained_attack_losses_not_missed_on_zero_order_steps(self):
        for cond, loss_field in ((("heavy", "none"), "spear_damage"),
                                 (("none", "crew"), "tc_received")):
            with self.subTest(cond=cond):
                full = sr.play(PLAN, RULES, SYNTH_CLOSE, 1, cond, False, _const("front"))
                step1 = sr.play(PLAN, RULES, SYNTH_CLOSE, 1, cond, False,
                                _const("front"), horizon_s=2)
                zero_order_steps = [s for s in full["steps"] if s["orders"] == 0]
                self.assertTrue(zero_order_steps, "expected sustained-order steps with 0 new orders")
                self.assertLess(full["metrics"]["orders"], full["metrics"]["decisions"])
                self.assertGreater(full["metrics"]["rider_hp"], step1["metrics"]["rider_hp"])
                self.assertGreater(full["metrics"][loss_field], step1["metrics"][loss_field])
                self.assertGreater(full["metrics"]["swings"], step1["metrics"]["swings"])
                self.assertEqual(full["metrics"]["rider_deaths"], 1)

    def test_death_termination_never_calls_choose_after_wipeout(self):
        for riders, cond in ((1, ("heavy", "none")), (1, ("none", "crew")),
                             (2, ("heavy", "crew"))):
            with self.subTest(riders=riders, cond=cond):
                calls = []

                def choose(x):
                    self.assertGreater(x["riders"], 0)
                    calls.append(x["riders"])
                    return "front"

                res = sr.play(PLAN, RULES, SYNTH_CLOSE, riders, cond, False, choose, horizon_s=20)
                m = res["metrics"]
                self.assertEqual(len(calls), m["decisions"])
                self.assertEqual(len(calls), len(res["steps"]))
                self.assertLess(m["final_tick"], 20 * PLAN["timing"]["hz"])
                self.assertEqual(m["rider_deaths"], riders)
                self.assertEqual(m["rider_hp"], 100 * riders)
                self.assertEqual(m["own_loss"], 135.0 * riders)

                # Reference settlement advancing all the way to horizon_s=20 with no knight orders.
                w, pair = battle.setup(PLAN, RULES, SYNTH_CLOSE, riders, cond, False)
                prev = None
                while w.outcome is None:
                    v = w.observe(pair.player)
                    x = fp.view_features(v, pair.player, PLAN, prev)
                    prev = sum(u.hp for u in actors(v, PLAN["roles"]))
                    battle.advance(w, pair, PLAN, v, "front" if x["riders"] else "withdraw")
                ref = battle.outcome(w, PLAN["roles"])
                self.assertEqual({k: m[k] for k in OUTCOME_KEYS}, ref)

        # With 2 riders, choose still runs while 1 rider remains alive, then stops at 0.
        seen_counts = []

        def track(x):
            seen_counts.append(x["riders"])
            return "front"

        pair_res = sr.play(PLAN, RULES, SYNTH_OFFSET, 2, ("heavy", "crew"), False,
                           track, horizon_s=20)
        self.assertIn(2, seen_counts)
        self.assertNotIn(0, seen_counts)
        self.assertEqual(pair_res["metrics"]["rider_deaths"], 2)
        self.assertLess(pair_res["metrics"]["final_tick"], 20 * PLAN["timing"]["hz"])

    def test_mirror_symmetry_and_hidden_garrison_privacy(self):
        conditions = (
            ("none", "none"), ("light", "none"), ("heavy", "none"),
            ("none", "empty"), ("none", "crew"), ("light", "crew"),
        )
        for layout in (SYNTH_CLOSE, SYNTH_OFFSET):
            for riders in (1, 2):
                for cond in conditions:
                    for policy in (_const("front"), _const("raid"), _const("withdraw"),
                                   lambda x: decide("manual", x), _switching):
                        with self.subTest(layout=layout.id, riders=riders, cond=cond):
                            fwd = sr.play(PLAN, RULES, layout, riders, cond, False,
                                          policy, horizon_s=12)
                            rev = sr.play(PLAN, RULES, layout, riders, cond, True,
                                          policy, horizon_s=12)
                            self.assertEqual(fwd, rev)

        # Extended horizon (30s) reaches rally arrival and stays mirror-symmetric with 3 riders.
        for act in fp.ACTIONS:
            fwd = sr.play(PLAN, RULES, SYNTH_MID, 3, ("light", "none"), False,
                          _const(act), horizon_s=30)
            rev = sr.play(PLAN, RULES, SYNTH_MID, 3, ("light", "none"), True,
                          _const(act), horizon_s=30)
            self.assertEqual(fwd, rev)
        self.assertGreater(fwd["events"]["counts"].get("arrive", 0), 0)

        # Hidden crew must not leak into any withdraw trajectory; event summary still distinguishes it.
        empty = sr.play(PLAN, RULES, SYNTH_CLOSE, 1, PLAN["variants"]["empty"], False,
                        _const("withdraw"), horizon_s=8)
        crew = sr.play(PLAN, RULES, SYNTH_CLOSE, 1, PLAN["variants"]["occupied"], False,
                       _const("withdraw"), horizon_s=8)
        self.assertEqual(empty["steps"], crew["steps"])
        self.assertEqual(empty["metrics"], crew["metrics"])
        self.assertNotEqual(empty["events"]["digest"], crew["events"]["digest"])
        # On opening step before arrows land, front sees identical features for empty vs crew.
        empty_f = sr.play(PLAN, RULES, SYNTH_CLOSE, 1, ("none", "empty"), False,
                          _const("front"), horizon_s=2)
        crew_f = sr.play(PLAN, RULES, SYNTH_CLOSE, 1, ("none", "crew"), False,
                         _const("front"), horizon_s=2)
        self.assertEqual(empty_f["steps"][0]["x"], crew_f["steps"][0]["x"])

    def test_frozen_policy_rule_and_synthetic_tree_interoperate(self):
        rng = Random(42)
        rows = []
        for _ in range(30):
            riders = rng.randint(1, 3)
            spears = rng.choice([0, 1, 2 * riders])
            workers = rng.randint(0, 1)
            x = dict(
                riders=riders, workers=workers, spears=spears, pikes=rng.randint(0, spears),
                spears_per_rider=round(spears / riders, 4),
                worker_range=12 if workers else fp.FAR, worker_hp=25 if workers else 0,
                spear_range=10 if spears else fp.FAR, tc_range=fp.FAR,
                mean_hp=100.0, recent_loss=0,
            )
            label = "withdraw" if spears else ("raid" if workers else "front")
            rows.append(dict(x=x, label=label))
        tree = fit(rows, PLAN["features"], list(fp.ACTIONS), dict(PLAN["learner"], max_depth=2))

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pins = dict(examples="0" * 64)
            pins["model"] = archive.store(folder / "fit/model.json", tree)
            pins["shuffled"] = archive.store(folder / "fit/shuffled.json", tree)
            pins["environment"] = archive.store(folder / "environment.json", dict(
                schema="tactical-clone.snapshot.v1", phase="study", revision=fp.PINS["engine"]))
            pins["lock"] = archive.store(folder / "fit/lock.json", dict(
                inputs=pins["examples"], weights=pins["model"], environment=pins["environment"],
                train=dict(shuffled_weights=pins["shuffled"])))
            bundle = fp.load(folder, pins=pins)

            def tree_choose(x):
                return fp.query(x, PLAN, bundle, policies=("clone",))["policies"]["clone"]["action"]

            def rule_choose(x):
                return fp.query(x, PLAN, policies=("manual",))["policies"]["manual"]["action"]

            out_tree = sr.play(PLAN, RULES, SYNTH_CLOSE, 1, ("light", "none"), False,
                               tree_choose, horizon_s=8)
            out_rule = sr.play(PLAN, RULES, SYNTH_CLOSE, 1, ("light", "none"), False,
                               rule_choose, horizon_s=8)
            self.assertEqual(out_tree["metrics"]["all_withdraw"], 1)
            self.assertEqual(out_rule["metrics"]["all_withdraw"], 1)
            self.assertEqual(out_tree, sr.play(PLAN, RULES, SYNTH_CLOSE, 1, ("light", "none"),
                                               True, tree_choose, horizon_s=8))


class ValidationAndOutcomeBoundaries(unittest.TestCase):
    def test_rejects_illegal_actions(self):
        bad_actions = (None, "", "attack", "move", "retreat", "FRONT", 0, 1, True,
                       ["front"], ("raid",))
        for bad in bad_actions:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "illegal action"):
                sr.play(PLAN, RULES, SYNTH_CLOSE, 1, ("none", "none"), False,
                        _const(bad), horizon_s=4)

        # Illegal action on a later step is also rejected immediately.
        calls = 0

        def fail_second(_x):
            nonlocal calls
            calls += 1
            return "front" if calls == 1 else "retreat"

        with self.assertRaisesRegex(ValueError, "illegal action"):
            sr.play(PLAN, RULES, SYNTH_CLOSE, 1, ("none", "none"), False, fail_second, horizon_s=6)
        self.assertEqual(calls, 2)

    def test_rejects_bad_arguments_and_horizons(self):
        plan_before = deepcopy(PLAN)
        for bad_h in (0, -2, 1, 3, 4.0, True, "4"):
            with self.subTest(horizon_s=bad_h), self.assertRaises(ValueError):
                sr.play(PLAN, RULES, SYNTH_CLOSE, 1, ("none", "none"), False,
                        _const("front"), horizon_s=bad_h)
        self.assertEqual(PLAN, plan_before)

        bad_calls = [
            (dict(layout=("s1", 1)), "layout"),
            (dict(riders=0), "riders"),
            (dict(riders=True), "riders"),
            (dict(riders=1.5), "riders"),
            (dict(condition="clear"), "condition"),
            (dict(condition=("none",)), "condition"),
            (dict(condition=("spear", "none")), "condition"),
            (dict(condition=("none", "tower")), "condition"),
            (dict(reverse=0), "reverse"),
            (dict(reverse=1), "reverse"),
            (dict(choose="front"), "choose"),
        ]
        for override, msg in bad_calls:
            kwargs = dict(
                plan=PLAN, rules=RULES, layout=SYNTH_CLOSE, riders=1,
                condition=("none", "none"), reverse=False, choose=_const("front"), horizon_s=4,
            )
            kwargs.update(override)
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, msg):
                sr.play(**kwargs)

        bad_plan = deepcopy(PLAN)
        bad_plan["actions"] = list(reversed(PLAN["actions"]))
        with self.assertRaisesRegex(ValueError, "action order"):
            sr.play(bad_plan, RULES, SYNTH_CLOSE, 1, ("none", "none"), False,
                    _const("front"), horizon_s=4)

    def test_command_acceptance_check_catches_rejections_and_omissions(self):
        def fake_rejected_advance(w, pair, plan, view, action):
            moves, replies = battle.advance(w, pair, plan, view, action)
            w.counts["rejected"] += 1
            return moves, replies

        with patch.object(sr, "advance", side_effect=fake_rejected_advance):
            with self.assertRaisesRegex(ValueError, "rejected or omitted"):
                sr.play(PLAN, RULES, SYNTH_CLOSE, 1, ("none", "none"), False,
                        _const("front"), horizon_s=2)

        def fake_omitted_advance(w, pair, plan, view, action):
            moves, replies = battle.advance(w, pair, plan, view, action)
            w.counts["accepted"] -= 1
            return moves, replies

        with patch.object(sr, "advance", side_effect=fake_omitted_advance):
            with self.assertRaisesRegex(ValueError, "rejected or omitted"):
                sr.play(PLAN, RULES, SYNTH_CLOSE, 1, ("none", "none"), False,
                        _const("front"), horizon_s=2)

    def test_outcome_matches_exact_rational_and_documents_old_boundaries(self):
        # Compare reused battle.outcome metrics against exact Fraction accounting on repeating ratios.
        for cond, action in ((("light", "none"), "front"), (("heavy", "none"), "front"),
                             (("none", "empty"), "front"), (("none", "crew"), "front")):
            with self.subTest(cond=cond):
                res = sr.play(PLAN, RULES, SYNTH_CLOSE, 1, cond, False, _const(action))
                m = res["metrics"]
                # Re-run world to inspect raw damage events for direct comparison.
                w, pair = battle.setup(PLAN, RULES, SYNTH_CLOSE, 1, cond, False)
                prev = None
                while w.outcome is None:
                    v = w.observe(pair.player)
                    x = fp.view_features(v, pair.player, PLAN, prev)
                    prev = sum(u.hp for u in actors(v, PLAN["roles"]))
                    if not x["riders"]:
                        break
                    battle.advance(w, pair, PLAN, v, action)
                ref_outcome = battle.outcome(w, PLAN["roles"])
                self.assertEqual({k: m[k] for k in OUTCOME_KEYS}, ref_outcome)

                spawned = {e["actor"]: e["kind_name"] for e in w.events if e["event"] == "spawn"}
                dmg = {k: 0 for k in PLAN["roles"].values()}
                for e in w.events:
                    if e["event"] == "damage":
                        dmg[spawned[e["target"]]] += e["damage"]

                def exact_loss(role):
                    spec = RULES.types[PLAN["roles"][role]]
                    return Fraction(dmg[spec.name] * sum(spec.cost), spec.hp)

                exact_enemy = sum(exact_loss(r) for r in ("target", "light", "heavy"))
                exact_own = exact_loss("mounted")
                self.assertLessEqual(abs(m["enemy_loss"] - float(exact_enemy)), 5e-7)
                self.assertLessEqual(abs(m["own_loss"] - float(exact_own)), 5e-7)
                self.assertLessEqual(abs(m["utility"] - float(exact_enemy - exact_own)), 5e-7)
                self.assertEqual(m["rider_hp"], m["spear_damage"] + m["tc_received"])
                if cond == ("none", "empty"):
                    # Old outcome excludes fort damage from enemy_loss/utility by design.
                    self.assertGreater(m["tc_inflicted"], 0)
                    self.assertEqual(m["enemy_loss"], float(exact_enemy))


if __name__ == "__main__":
    unittest.main()

"""Tests for the continuity of the naval study, independent of native game assets."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Rules
from sim.economy import audit
from sim.run import run
from tools.sim_campaign import setup, protocol
from tools.sim_campaign_referee import local_control
from tools.sim_campaign_report import canonical, paired, persist, replay_actions, trial


class CampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()
        cls.seed = protocol()["pilot"][0]

    def test_initial_information_and_observed_temptation(self):
        # The defender cannot inspect the hidden castle switch, attacker
        # treasury or passenger list. Orders match until sight changes.
        a, b = [setup(case) for case in ("pursue", "absence")]
        w0, bots0, atk, defense, chart, cfg = a
        w1, bots1 = b[:2]
        v0, v1 = w0.observe(defense), w1.observe(defense)
        self.assertEqual(v0, v1)
        self.assertNotIn("castle", bots0[defense].cfg)
        self.assertNotIn("attack_stock", bots0[defense].cfg)
        self.assertNotIn("troops", bots0[defense].cfg)
        self.assertNotIn("screen", bots0[atk].cfg)
        self.assertNotIn("defend_stock", bots0[atk].cfg)
        self.assertEqual(bots0[defense](v0), bots1[defense](v1))
        self.assertIn("castle", {u.kind for u in w0.observe(atk).own})
        self.assertFalse(any(t.kind == "castle" for t in v0.visible))
        self.assertTrue(all(not hasattr(bot, "world") for bot in bots0.values()))

    def test_equal_ledger_is_by_resource_with_workers_and_shore_distance_matched(self):
        for flip in (True, False):
            w, bots, a, b, chart, _ = setup("equal_ledger", mirror=flip, swap=not flip)
            totals = []
            for seat in (a, b):
                us = [u for u in w.units.values() if u.owner == seat]
                self.assertEqual(sum(u.kind == "villager" for u in us), 7)
                totals.append(
                    [n + sum(w.spec(u).cost[i] for u in us) for i, n in enumerate(w.players[seat].stock)]
                )
                (tc,) = [u for u in us if u.kind == "town_center"]
                self.assertEqual(chart.local(tc.pos)[0], -16 if seat == a else chart.channel + 16)
            self.assertEqual(totals[0], totals[1])
            self.assertEqual(a, 1 if flip else 2)
            self.assertEqual(w.players[a].slot.facing, -1 if flip else 1)
            self.assertGreater(16 - 2, self.rules.types["cannon_galleon"].reach)

    def test_keeps_cargo_sight_queues_and_outstanding_decisions_across_fork(self):
        w, bots, *_ = setup()
        run(w, bots, until=32)
        self.assertTrue(any(u.queue for u in w.units.values()))
        self.assertTrue(any(u.cargo for u in w.units.values()))
        self.assertTrue(any(p.handles for p in w.players.values()))
        clone, agents = deepcopy((w, bots))
        self.assertIs(agents[1].rules, bots[1].rules)
        self.assertIsNot(agents[1].marks, bots[1].marks)
        self.assertEqual(clone.checksum(), w.checksum())
        run(clone, agents, until=64)
        self.assertEqual(w.time, 32)
        run(w, bots, until=64)
        self.assertEqual(clone.checksum(), w.checksum())
        self.assertEqual(clone.events, w.events)
        self.assertEqual([a.log for a in agents.values()], [a.log for a in bots.values()])
        audit(w)

    def test_ledger_and_independent_order_replay(self):
        row, raw = trial("pursue", self.seed, False, False, self.rules)
        self.assertGreater(row["castle_sinks"], 0)
        self.assertIsNotNone(row["pressure"]["first_window"])
        self.assertGreater(row["intercepted"], 0)
        self.assertGreater(row["bombard_damage"], 0)
        self.assertLess(row["vanguard_s"], row["main_s"])
        self.assertEqual(row["main_count"], len(protocol()["defaults"]["troops"]))
        for role, seat in (("attack", "1"), ("defend", "2")):
            self.assertEqual(
                sum(row[role]["loss_by_period"].values()), raw["outcome"]["players"][seat]["loss_value"]
            )
            self.assertGreater(sum(row[role]["delivered"]), 0)
        # Nothing appears after tick zero without having been trained.
        spawned = {e["actor"] for e in raw["events"] if e["event"] == "spawn" and e["tick"]}
        born = {e["target"] for e in raw["events"] if e["event"] == "trained"}
        self.assertEqual(spawned, born)
        replay = json.loads(canonical(raw))
        self.assertEqual(replay_actions(replay, self.rules)["time"], row["end_s"])
        replay["actions"].pop(1)
        with self.assertRaises(ValueError):
            replay_actions(replay, self.rules)

    def test_limit_is_not_a_victory_and_holdout_is_not_opened(self):
        row, raw = trial("shortage", self.seed, True, True, self.rules, limit_s=40)
        self.assertEqual((row["result"], row["timeout_reason"]), ("timeout", "no_crossing"))
        self.assertEqual(raw["outcome"]["winners"], [])
        self.assertIsNone(row["main_s"])
        self.assertFalse(raw["metrics"]["intercepted"])
        self.assertRaises(ValueError, setup, protocol()["unopened"][0])
        self.assertRaises(ValueError, setup, cheat=True)
        self.assertRaises(ValueError, setup, troops=["knight"] * 6)
        self.assertRaises(ValueError, setup, troops=["galley"])
        self.assertRaises(ValueError, setup, screen=1)

    def test_measured_pressure_requires_an_uninterrupted_local_advantage(self):
        values = [(0, 3, 0), (5, 1, 0), (11, 2, 1), (22, 2, 2), (23, 2, 0), (35, 2, 1)]
        history = [
            dict(tick=t * 4, attack={"ring": list(range(a))}, defend={"ring": list(range(d))})
            for t, a, d in values
        ]
        self.assertEqual(
            local_control(history, 4, protocol()["referee"]),
            dict(first_window=23, cumulative_s=28, longest_s=12),
        )
        self.assertIsNone(local_control(history[:-1], 4, protocol()["referee"])["first_window"])

    def test_persistence_requires_complete_pairs_and_exact_bytes(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "actions.json.gz"
            persist(file, b"unchanged", False, True)
            persist(file, b"unchanged", True, True)
            with self.assertRaises(ValueError):
                persist(file, b"changed", True, True)
            with self.assertRaises(FileExistsError):
                persist(file, b"other", False, True)
        with self.assertRaises(ValueError):
            paired([], protocol(), "panel")

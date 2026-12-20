"""Fork integrity, information boundaries and accounting for the coastal controller."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Rules
from tools.sim_campaign import protocol
from tools.sim_campaign_report import canonical, persist, replay_actions
from tools.sim_inland import design, ledger, opening, trial
from tools.sim_inland_control import Expedition
from tools.sim_inland_report import conditions, summary


class InlandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()
        cls.plan = design()
        cls.seed = cls.plan["pilot"][0]
        cls.fork = opening("reserve", cls.seed, False, False, cls.rules)

    def test_public_gate_and_fog(self):
        base = self.fork
        self.assertTrue(base.reached)
        a, b = base.attack, base.defend
        self.assertLess(base.officers[a].marks["on_station"], base.state.time)
        before = base.state.observe(a)
        self.assertTrue(any(u.kind == "transport" for u in before.own))
        alternate = deepcopy(base.state)
        alternate.players[b].stock[0] += 800
        alternate.spawn(b, "pikeman", (alternate.grid.width - 1.5, 1.5))
        after = alternate.observe(a)
        self.assertEqual(before, after)
        for arm in self.plan["arms"]:
            left, right = [
                Expedition(deepcopy(base.officers[a]), arm, self.plan["budget"]) for _ in range(2)
            ]
            self.assertEqual(left(before), right(after))
            self.assertFalse(hasattr(left, "world"))
            self.assertNotIn("inland", left.captain.cfg)
            self.assertNotIn("guard", left.captain.cfg)

    def test_cash_constraints_and_capacity(self):
        a = self.fork.attack
        before = self.fork.state.observe(a)
        for n in (0, -1, True, 1.5, self.rules.types["transport"].transport + 1):
            self.assertRaises(
                ValueError,
                Expedition,
                self.fork.officers[a],
                "transfer",
                dict(self.plan["budget"], count=n),
            )
        self.assertRaises(
            ValueError,
            Expedition,
            self.fork.officers[a],
            "reinforce",
            dict(self.plan["budget"], support="knight"),
        )
        for arm in self.plan["arms"]:
            controller = Expedition(deepcopy(self.fork.officers[a]), arm, self.plan["budget"])
            orders = controller(replace(before, stock=(0, 0, 0, 0)))
            self.assertFalse(any(o.verb in ("train", "build") for o in orders))
            self.assertEqual(len({o.actor for o in orders}), len(orders))

    def test_same_history_and_paid_arrivals(self):
        base = self.fork
        expected = deepcopy(base.officers[base.attack].marks)
        earlier, raw = trial(base, "transfer")
        self.assertEqual(expected, base.officers[base.attack].marks)
        self.assertEqual(base.checkpoint, base.state.checksum())
        self.assertEqual(raw["actions"][: raw["prefix_actions"]], base.actions)
        self.assertEqual(raw["events"][: raw["prefix_events"]], base.state.events)
        self.assertEqual(earlier["arrived"], self.plan["budget"]["count"])
        self.assertEqual(earlier["arrived"], earlier["trained"])
        self.assertEqual(earlier["trained"], earlier["queued"]["archer"])
        self.assertLess(earlier["barracks_complete_s"], earlier["range_complete_s"])
        self.assertGreaterEqual(
            earlier["landed_s"] - earlier["range_complete_s"],
            self.rules.types["archer"].seconds * earlier["trained"],
        )
        self.assertLess(earlier["landed_s"], earlier["first_damage_s"])
        self.assertEqual(earlier["hits"] + earlier["pending"] + earlier["missed"], earlier["launches"])
        self.assertGreater(earlier["damaging_hits"], 0)
        self.assertEqual(earlier["rejected"], 0)
        for i in range(4):
            cost = sum(n * self.rules.types[name].cost[i] for name, n in earlier["queued"].items())
            cost += sum(self.rules.types[name].cost[i] for name in ("barracks", "range"))
            self.assertEqual(earlier["spent"][i], cost)
        events = raw["events"][raw["prefix_events"] :]
        built = {e["actor"]: e for e in raw["events"] if e["event"] == "spawn"}
        # Deliberate tampering cannot be hidden by a balanced terminal inventory.
        charged = next(e for e in events if e["event"] == "foundation")
        charged["cost"] = (0, 0, 0, 0)
        with self.assertRaisesRegex(ValueError, "wrong charge"):
            ledger(
                raw["outcome"]["players"][str(base.attack)],
                base.state.players[base.attack],
                events,
                {k: e["owner"] for k, e in built.items()},
                {k: e["kind_name"] for k, e in built.items()},
                base.attack,
                self.rules,
            )

    def test_terminal_before_gate_is_not_a_success(self):
        experiment = deepcopy(self.plan)
        campaign = protocol()
        experiment["budget"]["limit_s"] = campaign["defaults"]["limit_s"] = 15
        fork = opening("reserve", self.seed, True, True, self.rules, plan=experiment, campaign=campaign)
        self.assertFalse(fork.reached)
        finals = set()
        for arm in experiment["arms"]:
            row, raw = trial(fork, arm, plan=experiment)
            self.assertIsNone(row["branch_s"])
            self.assertEqual(row["result"], "timeout")
            self.assertEqual(row["spent"], (0,) * 4)
            self.assertEqual(raw["logs"]["support"], [])
            finals.add(replay_actions(json.loads(canonical(raw)), self.rules, plan=campaign)["time"])
        self.assertEqual(finals, {15})

    def test_search_uses_both_boundary_centers(self):
        routes = []
        for reflected in (False, True):
            captain = deepcopy(self.fork.officers[self.fork.attack])
            captain.chart = replace(captain.chart, mirror=reflected)
            controller = Expedition(captain, "sweep", self.plan["budget"])
            unit = next(u for u in self.fork.state.observe(self.fork.attack).own if u.kind == "knight")
            r = controller.specs[unit.kind].sight * 1.25
            far = controller.span + captain.chart.inland - 0.5
            controller.cleared = captain.chart.point(far - r, 0)
            radius, route = controller.search_route(unit)
            self.assertEqual(r, radius)
            self.assertIn(captain.chart.point(far, 0), route)
            routes.append([captain.chart.local(p) for p in route])
        self.assertEqual(routes[0], routes[1])

    def test_manifest_and_pair_integrity(self):
        self.assertRaises(ValueError, opening, "reserve", 0, False, False, self.rules)
        self.assertRaises(ValueError, trial, self.fork, "bonus")
        self.assertRaises(ValueError, conditions, dict(self.plan, panel=[self.seed]), "panel")
        self.assertRaises(ValueError, conditions, self.plan, "hidden")
        rows = []
        for case, seed, m, s in conditions(self.plan, "pilot"):
            for arm in self.plan["arms"]:
                rows.append(
                    dict(
                        case=case,
                        seed=seed,
                        mirror=m,
                        swap=s,
                        arm=arm,
                        attack_slot=1 + int(s),
                        prefix="x" * 64,
                        trial_sha256="y" * 64,
                        branch_s=18.0,
                        end_s=31.0,
                        result="timeout",
                        quiet_end=False,
                        capital_down_s=None,
                        arrived=0,
                        launches=0,
                        hits=0,
                        soldiers_left=1,
                        villagers_left=1,
                        rejected=0,
                    )
                )
        self.assertEqual(summary(rows, self.plan, "pilot")["mirrored_same"], len(rows) // 2)
        self.assertRaises(ValueError, summary, rows[1:], self.plan, "pilot")
        self.assertRaises(ValueError, summary, rows + [rows[0]], self.plan, "pilot")
        rows[0]["prefix"] = "z" * 64
        self.assertRaises(ValueError, summary, rows, self.plan, "pilot")

    def test_compressed_artifact_protection(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "example.json.gz"
            persist(p, b"one", False, True)
            self.assertRaises(FileExistsError, persist, p, b"two", False, True)
            persist(p, b"one", True, True)
            self.assertRaises(ValueError, persist, p, b"two", True, True)

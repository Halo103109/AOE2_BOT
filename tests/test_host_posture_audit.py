from copy import deepcopy
import json
from unittest import TestCase

from tools import host_posture_audit as audit


class LongWindows(TestCase):
    def setUp(self):
        self.data = json.loads(audit.RECEIPT.read_bytes())
        self.windows = self.data["windows"]

    def test_terminal_and_supply_counterfactual_are_not_pooled(self):
        audit.check(self.data)
        self.assertEqual(len(self.windows), 10)
        base = self.windows["posture/k-official"]
        self.assertEqual((base["tick"], base["result"], base["winners"]), (6627, "win", [1]))
        self.assertEqual(base["seats"]["2"]["resignations"], 1)
        k = base["seats"]["1"]
        self.assertEqual((k["scans"], k["helpers"]), (3314, 3313))
        self.assertEqual((k["rule_2991"], k["first_patrol"], k["patrols"], k["patrol_unit_ticks"]),
                         (4, 5726, 87, 218))
        for mode in ("supply", "battle"):
            other = self.windows[mode+"/k-official"]
            self.assertEqual((other["tick"], other["result"], other["winners"]), (8400, "unresolved", []))
        self.assertNotEqual(base["initial_wood"], self.windows["supply/k-official"]["initial_wood"])
        self.assertEqual(sum(w["missiles"]["unresolved"] for w in self.windows.values() if "missiles" in w), 4)

    def test_wrong_seat_timing_or_ledger_rejected_even_with_new_checksum(self):
        for key, value in (("sample", "net075"), ("scans", 123), ("idle", 200),
                           ("wood_delivered", 30000), ("wood_gathered", 30000), ("resignations", 1)):
            rows = deepcopy(self.windows)
            rows["posture/core-immortal"]["seats"]["1"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.check(audit.packet(rows))
        for key in ("training_eligible", "calibrated"):
            with self.assertRaises(ValueError):
                audit.check(self.data | {key: True})
        self.windows.pop("supply/k-official-legacy")
        with self.assertRaises(ValueError):
            audit.check(audit.packet(self.windows))

    def test_no_draw_inferred_at_a_time_cutoff(self):
        cutoff = dict(tick=8400, index=8400, time=4200.0, winners=[], status="running")
        self.assertEqual(audit.check_end(cutoff), "unresolved")
        self.assertEqual(audit.check_end(cutoff | {"status": "draw"}), "draw")
        for changes in ({"status": "timed_out"}, {"index": 10}, {"status": "win"},
                        {"winners": [2]}, {"tick": 8000, "index": 8000, "time": 4000}):
            with self.assertRaises(ValueError):
                audit.check_end(cutoff | changes)

    def test_projectile_cutoff_accepts_flights_but_rejects_missing_impacts(self):
        shots = dict(self.windows["battle/k-official"]["missiles"])
        n = shots.pop("launched")
        row = {"trajectories": {"global": dict(launched=n, outcomes=shots, incomplete=1, unfinished=1),
                                "enabled": True, "complete": False,
                                "issues": dict(unresolved_missiles=1, incomplete_missiles=1, orphan_impacts=0)}}
        self.assertEqual(audit.projectiles(row), shots | {"launched": n})
        row["trajectories"]["issues"]["orphan_impacts"] += 1
        with self.assertRaises(ValueError):
            audit.projectiles(row)
        self.windows["battle/k-official"]["missiles"]["unresolved"] = 0
        with self.assertRaises(ValueError):
            audit.check(audit.packet(self.windows))

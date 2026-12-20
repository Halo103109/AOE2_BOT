from copy import deepcopy
import json
import unittest

from sim import Rules
from sim.rules import digest
from tools.sim_ports import PROTOCOL, ROOT, Trial, aggregate, branches, controllers, setup


class PortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    def test_prefix_uses_real_deliveries_and_the_same_view_contract(self):
        trial = Trial("assembly", "patrol", home=13, opponent=4)
        w, coast = setup(trial, rules=self.rules)
        self.assertEqual(w.time, PROTOCOL["warmup_s"])
        player = w.players[13]
        self.assertEqual(player.slot.stock[0], 0)
        self.assertTrue(all(value > 0 for value in player.totals["delivered"][:3]))
        self.assertEqual(player.stock[0], player.totals["delivered"][0])
        self.assertFalse(w.produced)
        view = w.observe(13)
        self.assertFalse(view.visible)
        before = w.checksum()
        for action in trial.actions:
            bots = controllers(trial, action, coast, self.rules)
            orders = list(bots[13](view))
            self.assertEqual([o.item for o in orders if o.verb == "train"], ["galley"])
        self.assertEqual(w.checksum(), before)

    def test_same_opening_supports_distinct_delivery_and_loss_accounts(self):
        rows = branches(Trial("assembly", "interdict"), rules=self.rules)
        self.assertEqual(len({r["initial"] for r in rows}), 1)
        self.assertEqual(len({r["trace"] for r in rows}), 3)
        for row in rows:
            metrics = row["metrics"]
            self.assertEqual(metrics["rejected"], 0)
            self.assertGreater(metrics["launched"], 0)
            self.assertLessEqual(metrics["channel_held_s"], metrics["channel_clear_s"])
            self.assertEqual(metrics["spent"][0], self.rules.types["villager"].cost[0]*metrics["extra_workers"])
            self.assertEqual(metrics["spent"][1], self.rules.types["galley"].cost[1]*metrics["launched"])
            self.assertGreater(metrics["delivered_fish"], 0)
        streams, musters, raids = [r["metrics"] for r in rows]
        self.assertLess(streams["first_exit_s"], musters["first_exit_s"])
        self.assertGreater(raids["enemy_fish_losses"], 0)

    def test_blockade_censors_late_launches_and_charges_the_alternate_site(self):
        trial = Trial("blockade", "block")
        rows = branches(trial, rules=self.rules)
        self.assertEqual(len({r["initial"] for r in rows}), 1)
        keep, pause, rebuild, breakout = [r["metrics"] for r in rows]
        self.assertGreater(keep["own_losses"], 0)
        self.assertEqual(pause["launched"], 0)
        self.assertIsNone(pause["first_launch_s"])
        self.assertEqual(pause["idle_s"], PROTOCOL["window_s"])
        self.assertEqual(rebuild["extra_ports"], 1)
        self.assertGreater(rebuild["any_open_s"], rebuild["main_open_s"])
        self.assertEqual(rebuild["spent"][1], self.rules.types["dock"].cost[1]
                         + self.rules.types["galley"].cost[1]*rebuild["launched"])
        self.assertGreater(breakout["reserve_away_s"], 0)
        self.assertEqual(keep["reserve_away_s"], 0)
        for row in rows:
            m = row["metrics"]
            self.assertEqual(m["censored"]+m["observed_30"], m["launched"])
            self.assertLessEqual(m["escaped_30"], m["alive_30"])
            self.assertLessEqual(m["alive_30"], m["observed_30"])
            self.assertLessEqual(m["exited"], m["launched"])

    def test_unavailable_beach_is_explicit_and_reproducible(self):
        trial = Trial("blockade", "no_beach", reverse=True)
        _, coast = setup(trial, rules=self.rules)
        self.assertIsNone(coast.alternate())
        pause, rebuild = branches(trial, rules=self.rules, actions=["pause", "rebuild"])
        self.assertFalse(pause["fallback"])
        self.assertTrue(rebuild["fallback"])
        self.assertEqual(pause["trace"], rebuild["trace"])
        self.assertEqual(pause["final"], rebuild["final"])
        self.assertEqual(rebuild["metrics"]["extra_ports"], 0)
        self.assertEqual(rebuild["metrics"]["rejected"], 0)

    def test_no_blockade_does_not_force_an_unjustified_pause(self):
        trial = Trial("blockade", "clear")
        w, coast = setup(trial, rules=self.rules)
        orders = list(controllers(trial, "pause", coast, self.rules)[trial.home](w.observe(trial.home)))
        self.assertTrue(any(o.verb == "train" and o.item == "galley" for o in orders))
        low, low_coast = setup(Trial("blockade", "low_wood"), rules=self.rules)
        self.assertLess(low.players[trial.home].stock[1], self.rules.types["galley"].cost[1])
        self.assertIsNotNone(low_coast.alternate())
        self.assertRaises(ValueError, controllers, trial, "muster", coast, self.rules)

    def test_mirror_summary_excludes_missing_values(self):
        trial = Trial("blockade", "feint")
        row, = branches(trial, rules=self.rules, actions=["pause"])
        self.assertGreater(row["metrics"]["first_launch_s"], self.rules.types["galley"].seconds)
        self.assertGreater(row["metrics"]["recovered_s"], 0)
        self.assertRaises(ValueError, aggregate, [row])
        self.assertRaises(ValueError, aggregate, [row, row])
        mirror = deepcopy(row)
        mirror["reverse"] = True
        mirror["metrics"]["first_exit_s"] = None
        mirror["metrics"]["own_losses"] += 1
        table = aggregate([row, mirror])["blockade/feint/pause"]
        self.assertEqual(table["first_exit_s"], [row["metrics"]["first_exit_s"], 1])
        self.assertEqual(table["mirror_losses_differ"], 1)

    def test_unsupported_conditions_and_fixed_protocol(self):
        self.assertRaises(ValueError, Trial, "unknown", "patrol")
        self.assertRaises(ValueError, Trial, "assembly", "feint")
        self.assertRaises(ValueError, Trial, "blockade", "block", ally=2)
        self.assertRaises(ValueError, Trial, "assembly", "patrol", seed=True)
        self.assertNotIn(PROTOCOL["pilot_seed"], PROTOCOL["seeds"])
        self.assertEqual(PROTOCOL["interval_s"], 1)
        self.assertEqual(PROTOCOL["survival_s"], 30)

    def test_frozen_summaries_share_code_and_protocol_not_rule_values(self):
        reports = []
        keys = {f"{name}/{case}/{action}" for name, phase in PROTOCOL["phases"].items()
                for case in phase["cases"] for action in phase["actions"]}
        orientations = len(PROTOCOL["seeds"]) * len(PROTOCOL["mirror"])
        for profile in ("reference", "castle"):
            path = ROOT / "experiments/ports" / f"{profile}.json"
            report = json.loads(path.read_text(encoding="utf8"))
            self.assertEqual(report["protocol"], digest(PROTOCOL))
            self.assertEqual(report["seeds"], PROTOCOL["seeds"])
            self.assertFalse(report["pilot"] or report["rejected"])
            self.assertEqual(report["games"], len(keys)*orientations)
            self.assertEqual(set(report["cases"]), keys)
            for key, row in report["cases"].items():
                if key.startswith("blockade/"):
                    self.assertLessEqual(row["escaped_30"], row["alive_30"])
                    self.assertLessEqual(row["alive_30"], row["observed_30"])
                    self.assertEqual(row["fallbacks"], orientations if key.endswith("no_beach/rebuild") else 0)
                    self.assertLessEqual(row["main_open_s"], row["any_open_s"])
            reports.append(report)
        self.assertEqual(reports[0]["implementation"], reports[1]["implementation"])
        self.assertNotEqual(reports[0]["rules"], reports[1]["rules"])
        self.assertNotEqual(reports[0]["runs_sha256"], reports[1]["runs_sha256"])


if __name__ == "__main__":
    unittest.main()

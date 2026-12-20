import json
import unittest

from sim import Rules
from sim.rules import digest
from tools.sim_camps import Layout, PROTOCOL, ROOT, _dominance, aggregate, branches, decide, setup


class CampTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    def test_rule_override_is_paid_in_the_world_not_only_used_for_estimation(self):
        data = self.rules.export()
        data["types"]["lumber_camp"]["cost"] = [0, 125, 0, 0]
        custom = Rules.from_dict(data)
        result = branches(Layout("wood"), rules=custom)
        self.assertNotEqual(custom.fingerprint, self.rules.fingerprint)
        self.assertEqual(result["outcomes"]["depleted"]["spent"], [0, 125, 0, 0])

    def test_prefix_really_depletes_and_delivers_all_three_resources(self):
        for kind in PROTOCOL["resources"]:
            with self.subTest(kind=kind):
                w = setup(Layout(kind), rules=self.rules)
                self.assertEqual(w.time, PROTOCOL["warmup_s"])
                view = w.observe(2)
                self.assertEqual(sorted(n[3] for n in view.resources), [0, 1300])
                self.assertEqual(sum(w.players[2].totals["delivered"]), 6*self.rules.types["villager"].capacity)
                self.assertEqual(view.stock[1], 250)
                self.assertFalse(any(u.cargo for u in view.own))
                choice = decide(view, self.rules, kind, "estimate", 300)
                self.assertEqual(choice.camp, "lumber_camp" if kind == "wood" else "mining_camp")
                self.assertTrue(choice.build)

    def test_no_hidden_danger_leaks_into_the_estimator(self):
        views = {case: setup(Layout("wood", case), rules=self.rules).observe(2)
                 for case in ("far", "known", "hidden")}
        self.assertEqual(views["far"], views["hidden"])
        known, blind = [decide(views[k], self.rules, "wood", "estimate", 300)
                        for k in ("known", "hidden")]
        self.assertTrue(known.danger)
        self.assertEqual(known.reason, "danger")
        self.assertFalse(blind.danger)
        self.assertTrue(blind.build)
        self.assertTrue(decide(views["known"], self.rules, "wood", "depleted", 300).build)

    def test_budget_amount_time_price_and_crew_are_independent_inputs(self):
        for case, reason in (("reserve", "budget"), ("insufficient", "insufficient"),
                             ("few", "low_return"), ("thin", "low_return")):
            view = setup(Layout("gold", case), rules=self.rules).observe(2)
            self.assertEqual(decide(view, self.rules, "gold", "estimate", 300).reason, reason)
        view = setup(Layout("gold"), rules=self.rules).observe(2)
        self.assertFalse(decide(view, self.rules, "gold", "estimate", 50).build)
        self.assertFalse(decide(view, self.rules, "gold", "estimate", 300, price=0).build)
        self.assertTrue(decide(view, self.rules, "gold", "estimate", 300, price=1.2).build)

    def test_actual_delivery_charges_the_build_and_conserves_labor(self):
        row = branches(Layout("wood", "spread", -1, True), rules=self.rules)
        one, two, est = row["outcomes"].values()
        self.assertEqual(two["trace"], est["trace"])
        self.assertEqual(two["final"], est["final"])
        self.assertEqual(one["to_new"], 0)
        self.assertEqual(one["spent"], [0, 0, 0, 0])
        self.assertGreater(two["to_new"], 0)
        self.assertEqual(two["cash"][1], two["delivered"][1]-100)
        self.assertEqual(two["completed"], 1)
        self.assertEqual(len(two["order"]["targets"]), 3)
        self.assertGreaterEqual(two["labor"]["building"], self.rules.types["lumber_camp"].seconds)
        for arm in (one, two, est):
            self.assertEqual(sum(arm["labor"].values()), 6*300)

    def test_thin_vein_cannot_spend_undelivered_cargo(self):
        one, two, est = branches(Layout("stone", "thin"), rules=self.rules)["outcomes"].values()
        self.assertEqual(one["trace"], est["trace"])
        self.assertEqual(two["cash"][1], -100)
        self.assertEqual(two["cash"][3], two["delivered"][3])
        for row in (one, two, est):
            extracted = sum(row["delivered"])+row["held"]+sum(row["cargo_lost"])
            self.assertLessEqual(extracted, 70)
            self.assertLessEqual(row["idle_cargo"], row["held"])

    def test_known_hazard_declines_camp_but_does_not_fake_worker_safety(self):
        one, two, est = branches(Layout("wood", "known"), rules=self.rules)["outcomes"].values()
        self.assertEqual(est["trace"], one["trace"])
        self.assertEqual(two["spent"][1], 100)
        self.assertGreater(two["workers_lost"], 0)
        self.assertEqual(two["adjusted"][0], -two["workers_lost"]*self.rules.types["villager"].cost[0])
        self.assertEqual(two["adjusted"][1], two["delivered"][1]-100)
        self.assertGreater(two["labor"]["dead"], 0)

    def test_no_implicit_exchange_rate_and_reject_incomplete_geometry(self):
        self.assertEqual(_dominance([0, 0, 50], [0, -100, 500]), "trade")
        self.assertEqual(_dominance([0, 0, 50], [0, 0, 50]), "same")
        self.assertEqual(_dominance([0, 0, 50], [0, 0, 60]), "better")
        self.assertEqual(_dominance([0, 0, 50], [0, 0, 10]), "worse")
        row = dict(layout=dict(resource="wood", case="near", offset=0, mirror=True), outcomes={})
        self.assertRaises(ValueError, aggregate, [row])
        self.assertRaises(ValueError, aggregate, [row, row])
        self.assertRaises(ValueError, Layout, "food")
        self.assertRaises(ValueError, Layout, "wood", mirror="yes")
        self.assertRaises(ValueError, Layout, "wood", offset=10)

    def test_pinned_reports_share_code_and_protocol(self):
        ref, local = [json.loads((ROOT/f"experiments/camps/{key}.json").read_text(encoding="utf8"))
                      for key in ("reference", "castle")]
        self.assertEqual(ref["implementation"], local["implementation"])
        self.assertNotEqual(ref["rules"], local["rules"])
        self.assertNotEqual(ref["runs_sha256"], local["runs_sha256"])
        self.assertNotEqual(ref["cases"], local["cases"])
        expected = {f"{kind}/{case}" for kind in PROTOCOL["resources"] for case in PROTOCOL["cases"]}
        for report in (ref, local):
            self.assertEqual(report["protocol"], digest(PROTOCOL))
            self.assertEqual(report["resources"], ["food", "wood", "gold", "stone"])
            self.assertEqual(report["policies"], PROTOCOL["policies"])
            self.assertEqual((report["layouts"], report["games"]), (180, 540))
            self.assertEqual(set(report["cases"]), expected)
            for result in report["cases"].values():
                self.assertEqual(sum(result["decisions"].values()), 6)
                for comparison in result["comparisons"].values():
                    self.assertEqual(sum(comparison.values()), 6)

"""Checks for the ordinary island match instrument, including the published v1 records."""
from copy import deepcopy
import json
import unittest
from sim import Rules
from sim.economy import audit
from sim.run import report, run
from tools import sim_islands as lab


class IslandsReportTests(unittest.TestCase):
    def test_short_replay_with_missing_or_changed_order(self):
        rules = Rules.load()
        plan = lab.protocol()
        clock = dict(plan["clock"], limit_s=21)
        raw = lab.trial(plan["cases"][0], clock, rules, False)
        archive = json.loads(lab.canonical(raw))
        lab.replay(archive, rules)
        bad = deepcopy(archive)
        bad["events"][-1]["tick"] += 1
        self.assertRaises(ValueError, lab.replay, bad, rules)
        archive["actions"].pop(0)
        self.assertRaises(ValueError, lab.replay, archive, rules)

    def test_charges_cannot_be_erased(self):
        plan = lab.protocol()
        w, bots, cfg, homes = lab.prepare(
            plan["cases"][0], dict(plan["clock"], limit_s=60), Rules.load(), False
        )
        result = run(w, bots, interval=cfg.interval)
        charged = next(e for e in w.events if e["event"] == "queued")
        charged["cost"] = (0, 0, 0, 0)
        with self.assertRaisesRegex(ValueError, "price"):
            lab.judge(w, homes, result["players"]["1"], w.events, 1, bots[1].book, {})

    def test_overseas_placement_is_rejected(self):
        plan = lab.protocol()
        w, bots, _, homes = lab.prepare(plan["cases"][0], plan["clock"], Rules.load(), False)
        w.spawn(1, "scout", (53.5, 10.5))
        audit(w)
        with self.assertRaisesRegex(ValueError, "overseas"):
            lab.judge(w, homes, report(w)["players"]["1"], w.events, 1, bots[1].book, {})

    def test_frozen_evidence_checks_roles_and_mirrors(self):
        cases = lab.protocol()["cases"]
        for profile, counts in (("reference", (22, 217, 193, 20, 4)), ("castle", (36, 246, 215, 27, 4))):
            doc = json.loads((lab.PROTOCOL.parent / f"{profile}-v1.json").read_bytes())
            rows = doc["rows"]
            self.assertEqual(doc["summary"], lab.summarize(rows, cases))
            self.assertEqual(doc["native_trials"], 0)
            self.assertFalse(doc["training_eligible"])
            self.assertEqual(len(rows), 12)
            self.assertTrue(all(all(m.values()) for m in doc["summary"].values()))
            group = [r for r in rows if not r["mirror"]]
            all_seats = [s for r in group for s in r["seats"].values()]
            self.assertEqual(
                tuple(
                    sum(s[k] for s in all_seats)
                    for k in ("trained", "boardings", "landed", "drowned", "aboard")
                ),
                counts,
            )
            self.assertTrue(any(s["landed_damage"] > 0 for s in all_seats))
            self.assertEqual(sum(r["status"] == "timeout" for r in group), 5)
            for row in group:
                if row["case"] == "no_ferry":
                    self.assertFalse(
                        any(s["boardings"] or s["landed_damage"] for s in row["seats"].values())
                    )
                for seat in row["seats"].values():
                    self.assertGreaterEqual(seat["landed"], seat["surviving_landed"])
                    if seat["landed_damage"]:
                        self.assertLessEqual(seat["first_landing_s"], seat["first_landed_hit_s"])
            self.assertRaises(ValueError, lab.summarize, rows + [rows[0]], cases)
            self.assertRaises(ValueError, lab.summarize, rows[1:], cases)
            changed = deepcopy(rows)
            changed[0]["seats"]["1"]["drowned"] += 1
            self.assertRaises(ValueError, lab.summarize, changed, cases)

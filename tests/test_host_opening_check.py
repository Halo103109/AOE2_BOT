"""Check the public receipts and failure modes even on a clone without AI assets."""
from copy import deepcopy
import json
from unittest import TestCase

from tools import host_k_check as k, host_opening_check as host


class OpeningTests(TestCase):
    def test_receipt_fingerprints_and_limits(self):
        ref = json.loads(host.RECEIPT.read_bytes())
        items = ref["samples"]
        host.verify(ref, items)
        for key, report in items.items():
            with self.subTest(key=key):
                self.assertTrue(report["ok"])
                self.assertTrue(report["strict_first_stop"])
                self.assertTrue(report["allow_approximate"] and report["auto_gather"])
                self.assertTrue(report["approximations"])
                self.assertEqual((report["seconds"], report["scans"]), (32, 33))
                self.assertEqual(len(report["defines"]), 16)
                self.assertIn("up-1-player-team", report["defines"])
                self.assertFalse(report["rejected"])
                self.assertIn({"event": "trained", "item": "villager", "tick": 50},
                              report["completed"])
                for field in ("digest", "order_digest", "trace_digest"):
                    self.assertRegex(report[field], "^[0-9a-f]{64}$")
        self.assertEqual(items["net075"]["order_digest"], items["core060"]["order_digest"])
        self.assertGreater(items["net075"]["xs_calls"], 0)
        self.assertEqual(items["core060"]["xs_calls"], 0)
        self.assertEqual(items["rehoboam180k"]["blocked"]["empty_selection"], 39)
        self.assertNotIn("helper/gather", items["rehoboam180k"]["accepted"])

    def test_cannot_accept_missing_or_changed_samples(self):
        ref = json.loads(host.RECEIPT.read_bytes())
        subset = {"official": deepcopy(ref["samples"]["official"])}
        host.verify(ref, subset)
        subset["official"]["training_eligible"] = True
        for bad in (subset, {}, {"unverified": subset["official"]}):
            with self.assertRaises(ValueError):
                host.verify(ref, bad)
        ref["samples"]["core060"]["scans"] -= 1
        with self.assertRaisesRegex(ValueError, "invalid opening"):
            host.verify(ref, ref["samples"])

    def test_k_faults_and_negative_control(self):
        ref = json.loads(k.RECEIPT.read_bytes())
        self.assertEqual(ref["schema"], k.SCHEMA)
        self.assertFalse(ref["eligible_for_training"])
        self.assertEqual(ref["order_authority"], "J2")
        rows = ref["cases"]
        self.assertEqual(len(rows), 14)
        self.assertEqual(rows["unseen"], rows["empty"])
        a = rows["contact"]
        self.assertEqual((a["visible"], a["advice"], a["order"], a["completion_ticks"]),
                         (3, 1, "archer", 35*ref["hz"]))
        for bad in ("busy", "no_gold"):
            self.assertIsNone(rows[bad]["order"])
            self.assertIsNone(rows[bad]["completion_ticks"])
        for key in ("silent", "prefer_bow", "tie"):
            self.assertEqual(rows[key]["advice"], 0)
            self.assertEqual(rows[key]["order"], "archer")
        self.assertEqual(rows["silent"]["scores"], [0]*4)
        self.assertEqual(rows["silent"]["valid"], 0)
        log = ref["logged"]
        counts = log["counts"]
        self.assertEqual(log["model_sha256"], k.FROZEN)
        self.assertEqual(sum(log["observations_by_segment"]), counts["verified"])
        self.assertEqual(counts["reported_at_least_three"],
                         sum(v for key, v in counts.items() if key.startswith("requested_")))

    def test_join_checks_request_identity_and_never_uses_time_alone(self):
        r = dict(seat=1, serial=11, seconds=620, raw=[0]*6 + [55, 26, 70])
        order = dict(seat=1, order_serial=11, seconds=620, original=4, unit=7,
                     row=15, food=55, wood=26, gold=70)
        other = dict(order, order_serial=12)
        self.assertEqual(k.link([r], [other, order]), [(r, order)])
        for changed in ({"food": 54}, {"seconds": 621}, {"row": 12},
                        {"original": 7}, {"seat": 2}, {"unit": 83}):
            with self.assertRaises(ValueError):
                k.link([r], [dict(order, **changed)])
        for rows, orders in (([r], []), ([r, r], [order]), ([r], [order, order])):
            with self.assertRaises(ValueError):
                k.link(rows, orders)

"""Counterfactual checks must preserve missing calls and abstentions."""
from copy import deepcopy
from unittest import TestCase
import json

from tools import host_request_audit as audit


def trial():
    rows = {}
    for k, (count, kind, age) in audit.probe.CASES.items():
        n = 1 + (count if kind in audit.probe.source.SKIRM and not age else 0)
        rows[k] = dict(checks=1, calls=1, seen_input=n, proposals={"archer": 1},
                       reply=dict(skirm=n, ack=2, valid=1, counter=135-n, bow=20, advice=1))
    return dict(tick=8, cases=rows, age=2, seen=1)


class RequestEvidence(TestCase):
    def test_visibility_and_absent_call(self):
        row = trial()
        row["cases"]["six"] = dict(checks=0, calls=0, seen_input=None, reply=None, proposals={})
        v = audit.compare(row, "byzantines")
        self.assertEqual([v[k]["visible"] for k in ("three", "elite", "remembered", "spears", "six")],
                         [4, 4, 1, 1, None])
        self.assertEqual(v["six"]["proposal"], "none")
        self.assertTrue(v["three"]["changed_scores"])
        self.assertFalse(v["remembered"]["changed_scores"])

    def test_cannot_relabel_sightings_and_stale_replies(self):
        row = trial()
        for k, field, value in (("remembered", "seen_input", 4), ("elite", "seen_input", 1),
                                ("control", "proposals", {}), ("two", "calls", 0), ("six", "checks", 2)):
            changed = deepcopy(row)
            changed["cases"][k][field] = value
            with self.assertRaises(ValueError):
                audit.compare(changed, "byzantines")
        with self.assertRaises(ValueError):
            audit.compare(row, "britons")

    def test_grouped_proposals_and_neutral_reference(self):
        d = json.loads(audit.probe.RECEIPT.read_bytes())
        self.assertIs(d["training_eligible"], False)
        self.assertIs(d["extra_orders_committed"], False)
        self.assertIs(d["hypothetical"], True)
        self.assertEqual(set(d["runs"]), set(audit.INPUTS))
        for civ, group in d["runs"].items():
            self.assertEqual(group["input_digest"], audit.INPUTS[civ])
            self.assertEqual(group["scripts"], audit.probe.source.PINS[civ])
            self.assertEqual(group["two_to_three"], [])
            self.assertEqual(len(set(group["ticks"])), 17)
            a = group["cases"]
            self.assertEqual(a["remembered"]["proposed"], {"archer": 17})
            self.assertEqual(a["control"]["proposed"], {"archer": 17})
            self.assertEqual(a["three"]["switches"], a["two"]["switches"])
            self.assertEqual(len(a["three"]["switches"]), 2 if civ == "britons" else 3)
            self.assertEqual(a["three"]["score_changes"], 0 if civ == "britons" else 17)
            self.assertEqual(a["six"]["no_order"], a["six"]["no_check"])
            self.assertEqual(a["six"]["checks"], 16)

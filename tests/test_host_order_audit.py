"""Verify visibility at the instant an order was evaluated. No private sources needed."""
from copy import deepcopy
import json
from types import SimpleNamespace as NS
from unittest import TestCase

from tools import host_order_audit as audit


class OrderWindows(TestCase):
    def test_windows_do_not_mix_visibility_and_training_or_assume_control(self):
        receipt = json.loads(audit.RECEIPT.read_bytes())
        self.assertEqual(receipt["schema"], audit.SCHEMA)
        self.assertIs(receipt["training_eligible"], False)
        self.assertIs(receipt["unfinished"], True)
        self.assertEqual(receipt["scripts"], audit.source.PINS)
        for label, counts in (("britons", (17, 0, 31)), ("byzantines", (18, 18, 64))):
            r = receipt["windows"][label]
            self.assertEqual(sum(r["scans_by_seen"].values()), 1800)
            self.assertEqual(r["accepted_while_three_visible"], {})
            self.assertEqual(r["accepted_with_one_check"], {"archer": counts[0]})
            self.assertEqual(r["rules"]["9249"], counts[1])
            self.assertEqual(sum(r["three_by_age"].values()), counts[2])
            self.assertEqual(r["first_order_from_three"]["age"], 3)
            self.assertEqual(r["first_order_from_three"]["seen"], 0)
            self.assertTrue(r["sightings"]["three_seen"] > max(row["tick"] for row in r["evidence"]))
            for row in r["evidence"]:
                self.assertEqual(row["decision"]["skirm"], 0)
                self.assertEqual(row["checks"], 1)
                if label == "byzantines":
                    self.assertEqual(row["detail"]["advice"], 1)
                    self.assertEqual(row["detail"]["ack"], 2)
                else:
                    self.assertIsNone(row["detail"])

    def test_current_visible_hostiles_only_and_no_stale_readback(self):
        view = NS(tick=4, age=2, allies=(1, 3), visible=(
            NS(owner=2, kind="skirmisher"), NS(owner=4, kind="elite_skirmisher"),
            NS(owner=3, kind="skirmisher"), NS(owner=2, kind="spearman")),
            memory=(NS(owner=2, kind="elite_skirmisher"),), own=(NS(id=9, queue=("villager",)),))
        frame = NS(step=NS(tick=5), orders=[NS(actor=9, verb="train", item="archer")],
                   receipts=[NS(accepted=False, reason="unaffordable")])
        for hits in (0, 2):
            summary = dict(tick=4, hits={k: hits for k in audit.source.RULES}, goals={})
            row = audit.source.capture(view, frame, summary)
            self.assertEqual(row["seen"], 2)
            self.assertIsNone(row["decision"])
            self.assertIsNone(row["detail"])
            self.assertEqual(row["orders"], [dict(item="archer", queued=1, accepted=False,
                                                   reason="unaffordable")])
        with self.assertRaisesRegex(ValueError, "matching prior view"):
            audit.source.capture(view, frame, dict(summary, tick=2))

    def test_reject_mixed_scripts_and_timing(self):
        sample = dict(schema=audit.source.SCHEMA, training_eligible=False, status="running",
                      failure=None, tick=3600, seconds=1800, hz=2, layout="both", seed=11,
                      scripts=audit.source.PINS["britons"], civ="britons", rows=[])
        with self.assertRaisesRegex(ValueError, "initial"):
            audit.audit(sample)
        with self.assertRaisesRegex(ValueError, "package"):
            audit.audit(dict(sample, civ="byzantines"))
        with self.assertRaisesRegex(ValueError, "package"):
            audit.audit(dict(sample, training_eligible=True))
        scenario = dict(scripts={k: dict(script=v, rules=9254)
                                 for k, v in audit.source.PINS["britons"].items()},
                        humans=[], scenario=dict(civs=("britons", "britons")), reverse=False, seed=11)
        self.assertEqual(audit.source.validate_programs(scenario, "britons"), sample["scripts"])
        for field, value in (("reverse", True), ("humans", [2]), ("seed", 14)):
            with self.assertRaisesRegex(ValueError, "addresses"):
                audit.source.validate_programs(dict(scenario, **{field: value}), "britons")
        other = deepcopy(scenario)
        other["scripts"]["1"]["rules"] -= 1
        with self.assertRaisesRegex(ValueError, "addresses"):
            audit.source.validate_programs(other, "britons")

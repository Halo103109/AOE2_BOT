"""Synthetic paired validation; no private templates or original trace directory needed."""
from copy import deepcopy
from dataclasses import asdict
import json
import unittest

from tools import sim_traffic as lab, sim_traffic_review as review


class TrafficCheck(unittest.TestCase):
    def test_frozen_receipts_keep_harms_and_cutoffs(self):
        report = json.loads(review.SUMMARY.read_bytes())
        self.assertEqual(report["groups"], lab.protocol()["records"])
        self.assertEqual(report["mirrored_branches"], report["groups"] * 4)
        self.assertEqual(report["worker_pairs"], 9323)
        self.assertEqual(report["worker_pairs"], report["change"]["workers"])
        self.assertEqual(report["change"]["stalled_now"], 0)
        self.assertGreater(report["change"]["stalled_ever"], 0)
        self.assertGreater(report["change"]["no_return"], report["change"]["stalled_now"])
        self.assertGreater(report["shifts"]["received"]["lower"], 0)
        for v in report["shifts"].values():
            self.assertEqual(sum(v[k] for k in ("higher", "lower", "same")), report["groups"])
        rescore = json.loads(review.COMPARISON.read_bytes())
        self.assertEqual(rescore["traffic_rows"], report["rows_sha256"])
        self.assertTrue(rescore["post_hoc"])
        scores = rescore["delivery_distance"]
        self.assertGreater(
            scores["context"]["base"]["conditioned"], scores["context"]["base"]["nearest"]
        )
        self.assertLess(
            scores["context"]["change"]["conditioned"], scores["context"]["change"]["nearest"]
        )
        self.assertGreater(scores["book"]["change"]["conditioned"], scores["book"]["change"]["default"])

    def test_same_workers_and_orders(self):
        state = lab.State(2, 10, "sample")
        counts = (3, 3, 2, 2)
        point = lab.desired(state, counts)
        book = json.loads((lab.ROOT / "sim/openings.json").read_bytes())
        rules = lab.Rules.load()
        record = dict(context=state.context, counts=counts, orientations=[])
        for reverse in (False, True):
            w, side, gov = lab.source._scene(point, reverse, rules, book)
            orders, _ = lab.source._gather(w.observe(side), gov, point)
            raw = lab.monitor(w.fork(), side, orders, lab.protocol(), enabled=False)
            record["orientations"].append(
                dict(
                    seat=side,
                    initial=w.checksum(),
                    orders=[asdict(o) for o in orders],
                    final=raw["final"],
                    delivered=raw["delivered"],
                    carried=raw["carried"],
                    first_delivery_tick=raw["first"],
                    events=raw["events"],
                )
            )
        pairs = lab.experiment(record, lab.protocol(), rules, book)
        for item in pairs:
            self.assertEqual(item["base"]["orders"], item["change"]["orders"])
            self.assertEqual(item["change"]["metrics"]["workers"], 10)
            self.assertGreater(item["change"]["metrics"]["received"], 0)
        changed = deepcopy(record["orientations"][0])
        changed["events"].pop()
        with self.assertRaisesRegex(ValueError, "archived controls"):
            lab.check_base(changed, pairs[0]["base"])
        record["orientations"][0]["orders"].pop()
        with self.assertRaisesRegex(ValueError, "original assignment"):
            lab.experiment(record, lab.protocol(), rules, book)

    def test_reject_duplicate_missing_or_reassigned_workers(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            lab.summarize([dict(sha256="x")] * 2, 2)
        with self.assertRaisesRegex(ValueError, "missing"):
            lab.summarize([], 1)
        with self.assertRaisesRegex(ValueError, "worker count"):
            lab.summarize(
                [dict(sha256="x", base=dict(workers=1, max_stall_ticks=1), change=dict(workers=2))], 1
            )

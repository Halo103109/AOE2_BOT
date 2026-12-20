"""Small synthetic checks. No private bundles or Python snapshots required."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from tools import sim_export_review as review


def view(tick):
    return dict(tick=tick, hz=2, owner=1, allies=[1], stock=[0] * 4, age=1, pop=0,
                limit=5, techs=[], own=[], visible=[], memory=[], resources=[])


class ExportReviewTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(view=view(i), actions=[], teacher=teacher, next_view=view(i + 1),
                 inactive=False, terminated=False, truncated=i == 1, reward=None)
            for i, teacher in enumerate((None, []))
        ]
        self.header = dict(steps=2, tick=2, terminated=False, truncated=True)
        self.joint = [dict(orders=[[1, []]], teachers=labels, receipts=["private"])
                      for labels in ([], [[1, []]])]

    def inspect(self, rows):
        raw = b"".join((json.dumps(x) + "\n").encode() for x in rows)
        return review.inspect_rows(raw, 1, self.joint, self.header)

    def test_hold_is_a_label_absence_is_not(self):
        self.assertEqual(self.inspect(self.rows),
                         dict(rows=2, teacher_rows=1, teacher_holds=1, teacher_orders=0))
        self.rows[1]["teacher"] = None
        self.assertRaisesRegex(ValueError, "labels", self.inspect, self.rows)

    def test_wrong_seat_extra_fields_and_fabricated_reward_rejected(self):
        for key, extra in ((None, {"receipts": []}), (None, {"reward": 1}),
                           ("view", {"owner": 2}), ("next_view", {"world": "private"}),
                           ("view", {"visible": [{"raw_id": 10}]})):
            with self.subTest(extra=extra):
                rows = deepcopy(self.rows)
                (rows[0][key] if key else rows[0]).update(extra)
                self.assertRaises(ValueError, self.inspect, rows)

    def test_episode_boundary_and_continuity(self):
        self.assertRaisesRegex(ValueError, "length", self.inspect, self.rows[:1])
        for key in ("terminated", "truncated"):
            rows = deepcopy(self.rows)
            rows[0][key] = True
            self.assertRaisesRegex(ValueError, "boundary", self.inspect, rows)
        self.rows[1]["view"]["tick"] = 7
        self.assertRaisesRegex(ValueError, "discontinuity", self.inspect, self.rows)

    def test_order_labels_checked_against_own_seat_only(self):
        order = dict(actor=2, verb="stop", target=None, point=None, item=None)
        self.joint[0]["orders"].append([2, [order]])
        self.rows[0]["actions"] = [order]
        self.assertRaisesRegex(ValueError, "actions", self.inspect, self.rows)
        self.rows[0]["actions"] = []
        self.rows[1]["teacher"] = [order, order]
        self.joint[1]["teachers"] = [[1, [order, order]]]
        self.assertEqual(self.inspect(self.rows)["teacher_orders"], 2)

    def test_unverified_source_stops_before_import(self):
        with patch.object(review, "read", side_effect=ValueError("input hash mismatch")) as read, \
                patch.object(review, "frozen_api") as load:
            self.assertRaisesRegex(ValueError, "hash", review.review)
            self.assertEqual(read.call_args.args[1], review.RUNS[0][1])
            load.assert_not_called()
        self.assertRaisesRegex(ValueError, "hash", review.read, review.ROOT / "tools/sim_export_review.py", "0" * 64)

    def test_direct_match_order_parity_and_clock(self):
        batches = [dict(teachers=[[1, []]], orders=[[1, []]]) for _ in range(2)]
        trial = dict(clock=dict(hz=2, interval=3), final="w", actions=[[0, 1, []], [6, 1, []]])
        self.assertEqual(review.match_orders(batches, trial, dict(world="w")), {})
        self.assertRaisesRegex(ValueError, "world", review.match_orders, batches, trial, dict(world="x"))
        trial["actions"][1][0] = 5
        self.assertRaisesRegex(ValueError, "orders", review.match_orders, batches, trial, dict(world="w"))
        batches[0]["teachers"] = []
        self.assertRaisesRegex(ValueError, "teacher", review.match_orders, batches, trial, dict(world="w"))

    def test_existing_exports_are_not_replaced(self):
        with patch("sys.argv", ["review", "--export"]), patch.object(review, "OUTPUT", review.ROOT), \
                patch.object(review, "review") as process:
            self.assertRaisesRegex(ValueError, "exists", review.main)
            process.assert_not_called()


if __name__ == "__main__":
    unittest.main()

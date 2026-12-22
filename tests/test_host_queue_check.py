"""Private inputs are unnecessary for timeline and slot validation."""
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace as NS
from unittest import TestCase

from tools import host_queue_check as check, host_world_check as world


def window(source):
    seats = {}
    for k, sample in enumerate(check.windows.CASES[check.KEY].scripts, 1):
        r = source["seats"][sample]
        seats[str(k)] = dict(sample=sample, host={"script": r["script"]},
            timing=dict(first_500_food=r["food"], feudal_ahead=r["ahead"], feudal_front=r["first_front"],
                        max_tc_queue=r["max_queue"], readings=source["tick"]//2),
            events={"research/feudal": r["request"]+1, "reached_age/2": r["reached"]})
    return dict(seats=seats, status="running", seed=11, hz=2, seconds=1800, training_eligible=False,
                manual_empty=[], **{k: source[k] for k in
                ("control", "tick", "failure", "finished_window", "input_digest")})


def wrap(row):
    return check.windows.packet({check.KEY: row})


class QueueTests(TestCase):
    def setUp(self):
        self.ref = json.loads(check.RECEIPT.read_bytes())
        self.old = window(self.ref["previous"])
        self.new = window(self.ref["later"])

    def test_post_step_clocks_and_one_known_stop(self):
        out = check.compare(wrap(self.old), wrap(self.new))
        for k in ("previous", "later"):
            self.assertEqual(out[k]["seats"], self.ref[k]["seats"])
            for a in out[k]["seats"].values():
                self.assertEqual(a["duration"], 260)
        a, b = (out[k]["seats"]["rehoboam180k"] for k in ("previous", "later"))
        self.assertEqual([a[k]-b[k] for k in ("food", "request", "wait", "reached")],
                         [11, 20, 150, 170])
        self.assertFalse(self.ref["training_eligible"])

    def test_comparison_rejects_mismatched_inputs_bad_clock_or_new_failure(self):
        for change in (dict(training_eligible=True), dict(failure="stop"), dict(seed=12),
                       dict(input_digest="wrong"), dict(control={}), dict(finished_window=False)):
            with self.assertRaises(ValueError):
                check.compare(wrap(self.old), wrap(dict(self.new, **change)))
        for key, value in (("feudal_front", 0), ("feudal_ahead", 5), ("max_tc_queue", 6)):
            row = deepcopy(self.new)
            row["seats"]["1"]["timing"][key] = value
            with self.assertRaises(ValueError):
                check.compare(wrap(self.old), wrap(row))
        with self.assertRaisesRegex(ValueError, "historical"):
            check.compare(wrap(self.new), wrap(self.new))
        with self.assertRaisesRegex(ValueError, "intact"):
            check.compare(wrap(self.old), dict(wrap(self.new), samples_sha256="stale"))

    def test_only_extra_slots_for_validated_producers(self):
        types = dict(tc=NS(footprint=4, transport=0, garrison=15),
                     range=NS(footprint=3, transport=0, garrison=0))
        catalog = NS(ids={"tc": 1, "range": 2}, rules=NS(types=types))

        def slots(n=10, *, seats=15, digest=None):
            raw = json.dumps({"units": {"1": dict(id=1, garrison=seats),
                                        "2": dict(id=2, garrison=n)}}).encode()
            return world.training_capacity(catalog, raw, digest or sha256(raw).hexdigest(), types)
        self.assertEqual(slots(), {"range": 10})
        self.assertEqual(slots(0), {})
        for n in (True, -1, None, "10"):
            with self.assertRaises(ValueError):
                slots(n)
        with self.assertRaises(ValueError):
            slots(seats=14)
        with self.assertRaisesRegex(ValueError, "changed"):
            slots(digest="0"*64)

    def test_count_actual_state_changes_separately_from_accepted_orders(self):
        def view(*items):
            return NS(own=[NS(id=i, inside=h, order=NS(verb=task)) for i, h, task in items])
        a = view((1, 5, "idle"), (2, 0, "board"), (3, 5, "idle"))
        b = view((1, 0, "gather"), (2, 5, "idle"), (4, 5, "idle"))
        frame = NS(orders=[NS(verb="hold_inside", target=n) for n in (1, 0)],
                   receipts=[NS(accepted=result) for result in (True, False)])
        row = {"events": {}}
        check.windows.measure_shelter(a, b, 77, row, frame)
        self.assertEqual(row["events"], {"hold_inside/1": 77})
        self.assertEqual(row["shelter"], dict(settings={"hold_inside/1": 1}, boarded=1,
                         recruited_inside=1, exited=1, exited_to_resource=1, lost_inside=1, inside_peak=2))

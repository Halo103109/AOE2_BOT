"""Incomplete long windows and battle outcomes must stay distinct."""
from copy import deepcopy
import json
from unittest import TestCase

from tools import host_window_check as win


class WindowTests(TestCase):
    def setUp(self):
        self.summary = json.loads(win.RECEIPT.read_bytes())

    def test_six_active_seats_include_original_approximations(self):
        win.verify(self.summary)
        pairs = self.summary["samples"]
        self.assertEqual(set(pairs), set(win.source.CASES))
        self.assertEqual(len({seat["script"] for pair in pairs.values()
                              for seat in pair["seats"].values()}), 5)
        for pair in pairs.values():
            for seat in pair["seats"].values():
                self.assertEqual(seat["xs_requests"], seat["xs_calls"])
                self.assertGreater(seat["trained"]["villager"], 0)
                self.assertGreater(seat["worker_seconds"], 0)
                self.assertEqual(sum(seat["workers"].values()), seat["villagers"])
                self.assertLessEqual(seat["villagers"], seat["population"])
        self.assertGreater(pairs["k-official"]["seats"]["1"]["xs_calls"], 0)
        self.assertEqual(pairs["core-immortal"]["seats"]["2"]["shelter"]["exited_to_resource"], 2)
        reho = pairs["rehoboam-official"]["seats"]["1"]
        self.assertEqual((reho["idle_at_1500"], reho["workers"]["idle"], reho["ending_inside"]),
                         (0, 43, 0))

    def test_digest_and_semantic_check_are_separate(self):
        for key, value in (("training_eligible", True), ("unfinished", False), ("seconds", 1820),
                           ("samples_sha256", "wrong")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                win.verify(dict(self.summary, **{key: value}))
        for field, value in (("first_ticks", {}), ("ending_inside", 0), ("scans", 1700),
                             ("workers", {}), ("tags", {}), ("name", "official")):
            bad = deepcopy(self.summary)
            bad["samples"]["core-immortal"]["seats"]["1"][field] = value
            bad["samples_sha256"] = win.digest(bad["samples"])
            with self.subTest(field=field), self.assertRaises(ValueError):
                win.verify(bad)

    def test_old_stop_and_unmeasured_runs_are_not_counted(self):
        prior = json.loads(win.source.RECEIPT.read_bytes())
        with self.assertRaisesRegex(ValueError, "incomplete"):
            win.compact("core-immortal", prior["samples"]["core-immortal"])
        with self.assertRaises(ValueError):
            win.collect([])
        with self.assertRaises(ValueError):
            win.collect([dict(prior, samples_sha256="wrong")])

    def test_collect_checks_all_three_inputs_and_ledger(self):
        inputs = deepcopy(json.loads(win.source.RECEIPT.read_bytes())["samples"])
        for key, run in inputs.items():
            run.update(tick=3600, failure=None, finished_window=True)
            for pos, row in run["seats"].items():
                host = row["host"]
                host.update(scans=1800, manager_passes=1800)
                row["snapshots"]["3600"] = dict(row["snapshots"]["3000"],
                                               used=host["population"], stock=host["stock"])
                row["shelter"] = dict(boarded=2, recruited_inside=1, exited=1,
                                      lost_inside=1, exited_to_resource=1, inside_peak=3)
                row["timing"] = dict(readings=1800, sheltered=3, idle_outside=4,
                                     return_idle=0, total_workers=6000)
        packets = [win.source.packet({k: r}) for k, r in inputs.items()]
        collected = win.collect(packets)
        self.assertEqual(collected["samples"]["core-immortal"]["seats"]["1"]["ending_inside"], 1)
        for files in (packets[:1], packets + packets[:1]):
            with self.assertRaises(ValueError):
                win.collect(files)
        for field, failure in (("shelter", dict(exited=9)), ("timing", dict(idle_outside=6000))):
            broken = deepcopy(inputs)
            broken["k-official"]["seats"]["2"][field].update(failure)
            with self.assertRaisesRegex(ValueError, "ledger"):
                win.collect([win.source.packet(broken)])

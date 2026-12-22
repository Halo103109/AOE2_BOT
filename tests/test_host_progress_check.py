"""Validate the frozen five-minute diagnostic without game files or a GPU."""
from copy import deepcopy
import json
from unittest import TestCase

from tools import host_progress_check as progress


class ProgressTests(TestCase):
    def setUp(self):
        self.packet = json.loads(progress.RECEIPT.read_bytes())
        self.samples = self.packet["samples"]

    def test_coverage_and_execution(self):
        progress.verify(self.packet, self.samples)
        packages = set()
        for name, case in progress.CASES.items():
            row = self.samples[name]
            self.assertEqual((row["seed"], row["hz"], row["tick"], row["status"]),
                             (11, 2, 600, "running"))
            self.assertNotIn("winner", row)
            expected = {str(k): s for k, s in enumerate(case.scripts, 1) if s}
            self.assertEqual(row["manual_empty"],
                             [k for k, s in enumerate(case.scripts, 1) if not s])
            self.assertEqual({k: x["sample"] for k, x in row["seats"].items()}, expected)
            for x in row["seats"].values():
                host = x["host"]
                packages.add(host["script"])
                self.assertEqual((host["scans"], host["manager_passes"]), (300, 300))
                self.assertGreater(host["steps"], 0)
                self.assertGreater(host["rules"], 0)
                self.assertTrue(host["approximation_tags"])
                if x["sample"] in {"net075", "official"}:
                    self.assertGreater(host["calls"], 0)
        self.assertEqual(len(packages), 5)

    def test_use_completed_units_and_delivered_resources(self):
        for row in self.samples.values():
            for x in row["seats"].values():
                with self.subTest(script=x["sample"]):
                    host, start, ledger = x["host"], x["initial"], x["ledger"]
                    self.assertEqual(set(x["snapshots"]), {"90", "240", "600"})
                    end = x["snapshots"]["600"]
                    self.assertEqual(end["age"], 1)
                    self.assertEqual(start["stock"], [200, 200, 100, 150])
                    self.assertEqual(set(ledger), {"delivered", "collected", "spent"})
                    self.assertEqual(host["delivered"], ledger["delivered"])
                    self.assertEqual(host["stock"], end["stock"])
                    self.assertEqual(end["stock"], [
                        a+b-c for a, b, c in zip(start["stock"], ledger["delivered"],
                                                 ledger["spent"], strict=True)])
                    self.assertTrue(all(a >= b for a, b in zip(
                        ledger["collected"], ledger["delivered"], strict=True)))
                    self.assertGreater(ledger["delivered"][0], 0)
                    self.assertGreater(ledger["delivered"][1], 0)
                    self.assertFalse(x["removed"])
                    self.assertFalse(host["rejected"])
                    self.assertLess(x["events"]["build/house"], x["events"]["observed/house"])
                    self.assertEqual(host["completed"]["constructed/house"], end["finished"]["house"])
                    self.assertEqual(end["limit"], start["limit"]+5*end["finished"]["house"])
                    trained = host["completed"]["trained/villager"]
                    self.assertGreater(trained, 0)
                    workers = start["finished"]["villager"] + trained
                    self.assertEqual(sum(end["workers"].values()), workers)
                    self.assertEqual(end["finished"]["villager"], workers)
                    self.assertEqual((host["population"], end["used"]), (workers+1, workers+1))

    def test_split_herd_preserves_scenario_and_program_identity(self):
        packet = json.loads(progress.SPLIT.read_bytes())
        progress.verify(packet, packet["samples"])
        for key, row in packet["samples"].items():
            base = self.samples[key]
            self.assertEqual(row["control"]["herd_food"], [676, 676])
            self.assertEqual(row["control"]["offsets"], progress.OFFSETS)
            self.assertEqual(len(row["control"]["base_map_sha256"]), 64)
            self.assertNotEqual(base["input_digest"], row["input_digest"])
            for field in ("hz", "tick", "status", "seed", "manual_empty"):
                self.assertEqual(row[field], base[field])
            self.assertEqual(set(row["seats"]), set(base["seats"]))
            for i, seat in row["seats"].items():
                other = base["seats"][i]
                self.assertEqual(seat["sample"], other["sample"])
                self.assertEqual(seat["initial"], other["initial"])
                for field in ("script", "rules", "scans", "manager_passes"):
                    self.assertEqual(seat["host"][field], other["host"][field])
                self.assertGreater(seat["host"]["completed"]["trained/villager"], 0)

    def test_subset_comparison_preserves_full_reference_and_requires_completion(self):
        key = "core-immortal"
        progress.verify(self.packet, {key: self.samples[key]})
        with self.assertRaises(ValueError):
            progress.verify(progress.packet({key: self.samples[key]}), {key: self.samples[key]})
        with self.assertRaises(ValueError):
            progress.verify(self.packet, {})
        for field, value in (("tick", 599), ("training_eligible", True),
                             ("finished_window", False), ("failure", "unsupported")):
            changed = deepcopy(self.samples)
            changed[key][field] = value
            with self.assertRaises(ValueError):
                progress.verify(self.packet, changed)
            with self.assertRaises(ValueError):
                progress.verify(progress.packet(changed), changed)
        self.packet["samples_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            progress.verify(self.packet, self.samples)

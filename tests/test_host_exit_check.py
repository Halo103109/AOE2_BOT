"""Stored aggregate checks work without private packages or the game."""
from copy import deepcopy
import json
from unittest import TestCase

from tools import host_exit_check as exits, host_exit_windows as study


class ExitEvidence(TestCase):
    def setUp(self):
        self.data = json.loads(exits.RECEIPT.read_bytes())

    def test_only_resume_produces_delivery(self):
        self.assertEqual(set(self.data), set(exits.MODES))
        for name, row in self.data.items():
            self.assertEqual(name, row["mode"])
            exits.check(row)
            self.assertEqual(row["cases"]["wood"]["wood"], 40 if name == "resume" else 0)

    def test_wrong_passenger_non_delivery_and_overclaimed_scope_are_rejected(self):
        for field, value in (("stays", False), ("wood", 0), ("wood", -3), ("left", 0),
                             ("reasons", ["", "", "conflict"]), ("outside_verb", "move")):
            row = deepcopy(self.data["resume"])
            row["cases"]["wood"][field] = value
            with self.assertRaises(ValueError):
                exits.check(row)
        for field, value in (("training_eligible", True), ("isolated", False), ("script", "0"*64)):
            with self.assertRaises(ValueError):
                exits.check(self.data["resume"] | {field: value})
        self.data["previous"]["cases"]["wood"]["blocked"] = []
        with self.assertRaises(ValueError):
            exits.check(self.data["previous"])

    def test_continuous_windows_are_not_wins_and_retain_the_drop(self):
        packet = json.loads(study.RECEIPT.read_bytes())
        self.assertIs(packet["training_eligible"], False)
        self.assertIs(packet["finished_game"], False)
        self.assertEqual(set(packet["runs"]), set(exits.MODES))
        for m, r in packet["runs"].items():
            self.assertEqual(r["engine"], study.ENGINE[m])
            self.assertEqual(r["input_digest"], study.SEPARATE if m in ("separate", "resume") else study.BASE)
            for k, seat in r["seats"].items():
                self.assertEqual(seat["script"], exits.sites.programs()[k])
                self.assertEqual((seat["scans"], seat["manager_passes"]), (1800, 1800))
                s = seat["shelter"]
                self.assertEqual(s["boarded"] + s["recruited_inside"],
                                 s["exited"] + s["lost_inside"] + seat["ending_inside"])
        own = [packet["runs"][m]["seats"]["1"] for m in exits.MODES]
        self.assertEqual([x["sheltered_seconds"] for x in own], [1315, 1264, 41, 13])
        self.assertEqual([x["population"] for x in own], [64, 59, 71, 57])
        self.assertEqual([x["shelter"]["exited_to_resource"] for x in own], [0, 0, 2, 4])

    def test_missing_or_bundled_samples_fail(self):
        for value in ({}, {"samples": {study.KEY: {}}}, study.windows.source.packet({"wrong": {}})):
            with self.assertRaises(ValueError):
                study.summarize("resume", value)

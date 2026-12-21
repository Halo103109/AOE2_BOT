"""Final and sensitivity receipts must refer to the already pinned model."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.knight_search import assess, protocol as pr, report, selection, shards, stress


class Tests(unittest.TestCase):
    def test_published_consistency(self):
        pin = json.loads(assess.LOCK.read_bytes())
        doc = json.loads(report.PUBLIC.read_bytes())
        self.assertFalse(doc["release"])
        self.assertFalse(doc["calibrated"])
        self.assertEqual(doc["real_game_trials"], 0)
        self.assertEqual(doc["selection"], pin["selection"])
        self.assertEqual(doc["selected"], pin["selected"])
        self.assertEqual(doc["training"], pin["fit"])
        self.assertEqual(doc["eligible_for_calibration"], not doc["failed"])
        self.assertEqual(doc["failed"], [f"{phase}.{f}" for phase, rec in doc["phases"].items()
                                         for f in rec["failed"]])
        for name, row in doc["phases"].items():
            self.assertEqual(row["groups"], pr.plan()["groups"]["final"])
            self.assertEqual(row["passed"], not row["failed"])
            self.assertEqual(set(row["controls"]), set(pr.plan()[
                "stress_controls" if name.startswith("stress-") else "frozen"]))
            for c in row["controls"].values():
                self.assertEqual(c["utility"]["candidate"], row["candidate"]["utility"])
            if name.startswith("stress-"):
                self.assertEqual(row["episodes"], 3 * pin["roots"])
                self.assertEqual(row["config"], pr.plan()["stress"][int(name[-1])])
            else:
                self.assertEqual(row["roots"], pin["roots"])
                self.assertEqual(row["paths"], pin["roots"] * (20 if name == "validation" else 6))

    def test_rejected_action_or_incomplete_trace_fails(self):
        task = pr.groups("smoke")[0]
        entry = dict(steps=[dict(orders=2)], metrics=dict(decisions=1, orders=2),
                     events=dict(counts={}))
        with TemporaryDirectory() as tmp, patch.object(stress.fp, "load"), patch.object(
                selection, "controllers", return_value={"demo": lambda x: "withdraw"}), patch.object(
                stress.corpus, "direct", return_value=entry) as direct:
            args = (task, Path(tmp), None, {}, 0, "a"*64)
            k, digest, seen = stress.run_group(*args)
            self.assertFalse(seen)
            self.assertEqual(direct.call_count, len(list(pr.scenarios(task))))
            direct.reset_mock()
            self.assertEqual(stress.run_group(*args), (k, digest, True))
            direct.assert_not_called()
            with self.assertRaises(shards.ShardError):
                stress.run_group(*args[:-1], "b"*64)
            for bad in ("count", "rejected"):
                changed = deepcopy(entry)
                if bad == "count":
                    changed["metrics"]["orders"] += 1
                else:
                    changed["events"]["counts"]["rejected"] = 1
                direct.return_value = changed
                with self.assertRaisesRegex(ValueError, "inconsistent"):
                    stress.run_group(task, Path(tmp) / bad, None, {}, 1, "d"*64)

    def test_workers_and_unknown_schedule(self):
        with self.assertRaises(ValueError):
            stress.run(None, None, None, None, workers=0)
        with self.assertRaises(ValueError):
            assess.phase(None, None, None, None, "train")
        with self.assertRaises(ValueError):
            assess.check_outcome({}, "stress")

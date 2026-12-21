import json
from unittest import TestCase
from unittest.mock import patch

from training.apprentice import battle, followup as f


class Followup(TestCase):
    def test_declarations_held_fixed(self):
        f.check()
        rows = f.layouts()
        self.assertEqual([r["index"] for r in rows], list(range(40000, 40120)))
        self.assertEqual(len({k for r in rows for k in r["land"]}), len(rows)*2)
        with patch.object(f.battle_set, "geometry", return_value=("a", "b", "c")):
            with self.assertRaisesRegex(ValueError, "reused"):
                f.layouts()

    def test_benefit_cannot_hide_casualties(self):
        for skill, field, amount, guard in [("L04", "worker", 6, "dead"),
                                            ("B02", "never_fired", -0.06, "escort_dead")]:
            topic = f.TOPICS[skill]
            keys = set(f.ex.PLAN["guards"][topic]) | set(f.PLAN["comparisons"][skill]["nonincreasing"])
            vals = {k: dict(delta=0, hi=0, lo=0) for k in keys}
            vals[field] = dict(delta=amount, lo=amount, hi=amount)
            self.assertTrue(f.screen(skill, vals)["screen_passed"])
            vals[guard]["delta"] = 0.001
            self.assertFalse(f.screen(skill, vals)["screen_passed"])
            vals[guard]["delta"] = 0
            vals[field].update(lo=-1, hi=1)
            self.assertFalse(f.screen(skill, vals)["screen_passed"])

    def test_existing_validation_failure_can_be_replayed(self):
        # Diagnostic example only, deliberately not part of the new panel.
        trace = []
        _, report = battle.play("siege", 9026, 1, battle.blind, trace=trace)
        r = dict(index=9026, variant=1, mirror=False, trace=trace, report=report)
        out = f._siege_state(r)
        self.assertEqual(out["first30"], report["outcome"])
        self.assertEqual(out, f._siege_state(json.loads(json.dumps(r))))
        r["report"]["outcome"]["fired"] += 1
        with self.assertRaisesRegex(ValueError, "settlement"):
            f._siege_state(r)

    def test_disagreement_stops_job(self):
        with patch.object(f, "_trial", side_effect=[dict(dead=0), dict(dead=1)]):
            with self.assertRaisesRegex(ValueError, "mirror discrepancy"):
                f._job(("L04", dict(group="test", index=200), 0))

    def test_receipt_rejects_incomplete_or_wrong_panel(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        receipt = f.ex.load("apprentice-probes-v1")
        self.assertFalse(receipt["deployment"])
        self.assertEqual(receipt["mirror_pairs"], 960)
        self.assertEqual(receipt["mismatches"], 0)
        for k, r in receipt["skills"].items():
            self.assertEqual(r["layouts"], 120)
            self.assertEqual(r["pairs"], 480)
            self.assertEqual(f.screen(k, r["metrics"])["screen_passed"], r["screen_passed"])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            f.ex.write(root / "report.json", receipt)
            (root / "pairs.jsonl").touch()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                f.verify(root)
            (root / "pairs.jsonl").write_bytes(b'{"skill":"B02","group":"unknown","index":0,"variant":0}\n')
            with self.assertRaisesRegex(ValueError, "extraneous"):
                f.verify(root)

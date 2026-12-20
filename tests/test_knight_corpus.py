"""Keep training, validation and blind data physically separate."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from training.knight_search import corpus, protocol as pr, shards


class Corpus(unittest.TestCase):
    def test_boundaries(self):
        spec = pr.plan()
        pilot = pr.groups("smoke")
        self.assertEqual([p["family"] for p in pilot], ["p1", "p2"])
        self.assertEqual(sum(len(list(pr.scenarios(p))) for p in pilot), 24)
        with self.assertRaises(ValueError):
            pr.groups("final")
        with self.assertRaises(ValueError):
            pr.groups("final", final_lock="outdated")
        with self.assertRaises(ValueError):
            pr.groups("unused")
        for k, n in spec["groups"].items():
            rows = pr.groups(k, final_lock=spec["layouts_sha256"])
            self.assertEqual(len(rows), n)
            for family in rows:
                specs = list(pr.scenarios(family))
                keys = {(c["variant"], c["riders"], c["reverse"]) for c in specs}
                self.assertEqual(len(keys), 108)
                self.assertEqual({c["layout"] for c in specs}, {family["family"]})

    def test_verify_branch_and_observation_mismatch(self):
        from sim import Rules
        from training.tactical_clone import battle, frozen_policy as fp
        from training.knight_search import tree
        case = next(pr.scenarios(pr.groups("smoke")[0]))
        branch = tree.build(fp.study(), Rules.load(), battle.Layout(*case["row"]),
                            case["riders"], case["condition"], case["reverse"])
        self.assertEqual(len(corpus.verify_branch(case, branch, 8)), 64)
        branch["leaves"][8]["decisions"] += 1
        with self.assertRaisesRegex(ValueError, "differs"):
            corpus.verify_branch(case, branch, 8)
        branch["nodes"][0]["riders"] += 1
        with self.assertRaisesRegex(ValueError, "observation"):
            corpus.verify_branch(case, branch, 6)

    def test_reject_incomplete_shards(self):
        g = pr.groups("smoke")[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            study = pr.generator_id()
            with self.assertRaises(ValueError):
                list(corpus.read(root, "smoke"))
            shards.save(root, "smoke", g["family"], dict(group=g, cases=[], checks=[]), study=study)
            with self.assertRaisesRegex(ValueError, "different scenarios"):
                corpus._generate(root, g, study)
            self.assertFalse(shards.exists(root, "train", "inventory", study=study))
            with self.assertRaises(ValueError):
                corpus.prepare(root, "smoke", workers=0)

    def test_plan_change_fails_before_read(self):
        with patch.object(pr, "PLAN_HASH", "1" * 64):
            with self.assertRaisesRegex(ValueError, "unregistered plan"):
                pr.groups("train")


if __name__ == "__main__":
    unittest.main()

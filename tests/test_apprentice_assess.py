from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.apprentice import assess as a
from training.apprentice import evidence, execution as ex, reexecute


class Integrity(unittest.TestCase):
    def setUp(self):
        self.group = dict(group="case", index=200, split="validation")
        self.digests = {p: a.bd.digest(p) for p in ex.PLAN["comparison"]}
        self.rows = [dict(topic=t, group="case", index=200, variant=v, mirror=m, policy=p,
                          split="validation", teacher_disconnected=p != "demonstrator",
                          model_sha256=self.digests[p], report={}, **({"trace": []} if p == "student" else {}))
                     for t in a.battle.TOPICS for v in range(4) for p in self.digests for m in (False, True)]

    def read(self, rows, fingerprint=None):
        raw = b"".join(a.bd.raw(row)+b"\n" for row in rows)
        receipt = dict(plan=a.bd.digest(ex.PLAN), split="validation", controls="lock",
                       groups=[self.group], digests={t: self.digests for t in a.battle.TOPICS},
                       count=len(rows), ledger=fingerprint or sha256(raw).hexdigest())
        with TemporaryDirectory() as d, patch.object(a.battle_set, "design", return_value=[self.group]), \
                patch.object(ex, "read_controls"), patch.object(ex, "policies_hashes", return_value=self.digests):
            root = Path(d)
            ex.write(root / "receipt.json", receipt)
            (root / "military.jsonl").write_bytes(raw)
            return a.load_ledger(root, root, "lock")

    def test_panel_conservation(self):
        _, index = self.read(self.rows)
        self.assertEqual(len(index), 144)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.read(self.rows[:-1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.read(self.rows, "0"*64)
        with self.assertRaisesRegex(ValueError, "wrong run"):
            self.read(self.rows+[self.rows[0]])

    def test_rehashed_evidence_does_not_change_identity(self):
        for fields in (dict(split="final"), dict(teacher_disconnected=False), dict(mirror=0),
                       dict(variant=False), dict(model_sha256="a"*64), dict(label="guard")):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "wrong run"):
                self.read([dict(self.rows[0], **fields), *self.rows[1:]])

    def test_final_never_suggests_new_targets(self):
        with self.assertRaisesRegex(ValueError, "only validation"):
            a._weakness("B02", dict(split="final"), {})
        for i in range(12):
            for skill in ("N02", "N03", "N04"):
                self.assertEqual(a._scope("naval", skill, i), int(skill[1:]) == 2+i%3)
            self.assertTrue(a._scope("siege", "B02", i))

    def test_repeated_empty_or_late_decisions_blocked(self):
        for dec in ([], [(0, "hold", False)]*2, [(12, "hold", False)], [(1, "", False)]):
            rep = dict(issued=0, tick=12, decisions=dec, commands_sha256=ex.dataset.digest(dec),
                       features_sha256=ex.dataset.digest([]), outcome=dict(fired=0))
            with self.subTest(dec=dec), self.assertRaises(ValueError):
                evidence._report(rep, ["fired"], "test")

    def test_reexecute_checks_visible_state_and_student_identity(self):
        tr = []
        _, rep = a.battle.play("cavalry", 200, 0, a.battle.blind, trace=tr)
        rec = dict(topic="cavalry", index=200, variant=0, mirror=False, group="example:0",
                   trace=tr, report=rep, policy="student")
        with patch.object(a, "PREDICT", {"cavalry": a.battle.blind}, create=True):
            self.assertTrue(a._replay(rec))
        with patch.object(a, "PREDICT", {"cavalry": lambda *args: "other"}, create=True):
            with self.assertRaisesRegex(ValueError, "student decision"):
                a._replay(rec)
        changed = deepcopy(tr)
        changed[0]["x"]["self_hp"] += 1
        with self.assertRaisesRegex(ValueError, "observations"):
            reexecute.verify("cavalry", 200, 0, rep, trace=changed)
        comparison = a.reflection.compare(tr, changed, rep, rep)
        self.assertFalse(comparison["equal"])
        self.assertEqual(comparison["first_tick"], 0)
        self.assertEqual(comparison["features"], ["self_hp"])

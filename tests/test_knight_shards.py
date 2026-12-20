"""LAB-02 shard store: round trip, determinism, write-once reuse and strict refusals."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training.knight_search import shards as sh

STUDY = "0123456789abcdef" * 4
OTHER = "fedcba9876543210" * 4
PAYLOAD = {"layout": "k07", "seeds": [1, 2, 3], "score": -0.25, "ok": True,
           "notes": "合成 synthetic", "nested": {"z": None, "a": [1.5, {"b": []}]}}


class Shards(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def path(self, split="train", key="k07"):
        return self.root / split / f"{key}.json.gz"

    def raw(self, split="train", key="k07"):
        return gzip.decompress(self.path(split, key).read_bytes())

    def rewrite(self, doc, split="train", key="k07"):
        self.path(split, key).write_bytes(gzip.compress(sh._encoded(doc), mtime=0))

    def test_round_trip_digest_and_exists(self):
        self.assertFalse(sh.exists(self.root, "train", "k07", study=STUDY))
        digest = sh.save(self.root, "train", "k07", PAYLOAD, study=STUDY)
        self.assertRegex(digest, r"\A[0-9a-f]{64}\Z")
        self.assertTrue(sh.exists(self.root, "train", "k07", study=STUDY))
        loaded = sh.load(self.root, "train", "k07", study=STUDY)
        self.assertEqual(loaded, PAYLOAD)
        self.assertEqual(json.dumps(loaded, sort_keys=True), json.dumps(PAYLOAD, sort_keys=True))
        self.assertEqual([p.name for p in self.path().parent.iterdir()], ["k07.json.gz"])

    def test_deterministic_bytes_and_digest_binding(self):
        other = Path(self.tmp.name) / "again"
        a = sh.save(self.root, "train", "k07", PAYLOAD, study=STUDY)
        b = sh.save(other, "train", "k07", dict(reversed(list(PAYLOAD.items()))), study=STUDY)
        self.assertEqual(a, b)
        self.assertEqual(self.path().read_bytes(), (other / "train/k07.json.gz").read_bytes())
        self.assertEqual(self.path().read_bytes()[:10].hex(), "1f8b08000000000002ff")
        digests = {a, sh.save(other, "validation", "k07", PAYLOAD, study=STUDY),
                   sh.save(other, "train", "k08", PAYLOAD, study=STUDY),
                   sh.save(other / "s", "train", "k07", PAYLOAD, study=OTHER),
                   sh.save(other, "smoke", "k07", {**PAYLOAD, "score": -0.5}, study=STUDY)}
        self.assertEqual(len(digests), 5)

    def test_reuse_identical_and_refuse_different(self):
        digest = sh.save(self.root, "final", "f1", PAYLOAD, study=STUDY)
        before = self.path("final", "f1").read_bytes()
        with patch.object(sh.os, "link", side_effect=AssertionError("rewrote")), \
                patch.object(sh.gzip, "compress", side_effect=AssertionError("recompressed")):
            self.assertEqual(sh.save(self.root, "final", "f1", dict(PAYLOAD), study=STUDY), digest)
        for payload, study in (({**PAYLOAD, "score": 0.25}, STUDY), (PAYLOAD, OTHER),
                               ({**PAYLOAD, "ok": 1}, STUDY), ({**PAYLOAD, "score": -0.0}, STUDY)):
            with self.assertRaisesRegex(sh.ShardError, "different data|bound to another"):
                sh.save(self.root, "final", "f1", payload, study=study)
        self.assertEqual(self.path("final", "f1").read_bytes(), before)

    def test_argument_validation(self):
        bad_keys = ["", "1abc", "_a", "a" * 65, "a/b", "a\\b", "a.b", "..", "con", "Lpt9",
                    "nul", "é", "a b", "a\n", 7, None]
        for key in bad_keys:
            with self.subTest(key=key), self.assertRaises(sh.ShardError):
                sh.save(self.root, "train", key, PAYLOAD, study=STUDY)
        for key in ("a", "A" * 64, "Knight_2-b", "com0", "console"):
            sh.save(self.root, "smoke", key, PAYLOAD, study=STUDY)
        for split in ("test", "Train", "", None, ["train"]):
            with self.subTest(split=split), self.assertRaises(sh.ShardError):
                sh.exists(self.root, split, "k07", study=STUDY)
        for study in (STUDY.upper(), STUDY[:-1], STUDY + "0", "g" * 64, b"0" * 64, None):
            with self.subTest(study=study), self.assertRaises(sh.ShardError):
                sh.load(self.root, "train", "k07", study=study)
        self.assertFalse((self.root / "train").exists())

    def test_payload_must_be_native_json(self):
        bad = [[1], "x", None, {"a": (1, 2)}, {1: "a"}, {"a": float("nan")},
               {"a": float("inf")}, {"a": [float("-inf")]}, {"a": {1, 2}}, {"a": b"x"},
               {"a": {"b": object()}}]
        for payload in bad:
            with self.subTest(payload=repr(payload)), self.assertRaises(sh.ShardError):
                sh.save(self.root, "train", "k07", payload, study=STUDY)
        self.assertFalse(sh.exists(self.root, "train", "k07", study=STUDY))

    def test_size_limit(self):
        self.assertEqual(sh.LIMIT, 32 * 1024 * 1024)
        with patch.object(sh, "LIMIT", 400):
            with self.assertRaisesRegex(sh.ShardError, "size limit"):
                sh.save(self.root, "train", "k07", {"x": "a" * 400}, study=STUDY)
            sh.save(self.root, "train", "small", {"x": 1}, study=STUDY)
        self.assertFalse(self.path().exists())
        sh.save(self.root, "train", "big", {"x": "a" * 4000}, study=STUDY)
        with patch.object(sh, "LIMIT", 400), self.assertRaisesRegex(sh.ShardError, "size limit"):
            sh.load(self.root, "train", "big", study=STUDY)

    def test_corruption_is_never_silent(self):
        sh.save(self.root, "train", "k07", PAYLOAD, study=STUDY)
        good = self.path().read_bytes()
        cases = {"truncated": good[:-5], "half": good[: len(good) // 2], "empty": b"",
                 "flipped": good[:20] + bytes([good[20] ^ 1]) + good[21:],
                 "trailing": good + b"\0", "two members": good + good,
                 "plain json": gzip.decompress(good)}
        for name, blob in cases.items():
            with self.subTest(name):
                self.path().write_bytes(blob)
                for call in (sh.exists, sh.load):
                    with self.assertRaises(sh.ShardError):
                        call(self.root, "train", "k07", study=STUDY)
                with self.assertRaises(sh.ShardError):
                    sh.save(self.root, "train", "k07", PAYLOAD, study=STUDY)
                self.assertEqual(self.path().read_bytes(), blob)

    def test_tampered_envelopes(self):
        sh.save(self.root, "train", "k07", PAYLOAD, study=STUDY)
        doc = json.loads(self.raw())
        edits = [dict(doc, payload={**PAYLOAD, "score": 1.0}), dict(doc, sha256="0" * 64),
                 dict(doc, study=OTHER), dict(doc, split="validation"), dict(doc, key="k08"),
                 dict(doc, schema="knight-search.shard.v0"), dict(doc, extra=1),
                 {k: v for k, v in doc.items() if k != "sha256"}, dict(doc, payload=[1])]
        for index, edited in enumerate(edits):
            with self.subTest(index=index):
                self.rewrite(edited)
                with self.assertRaises(sh.ShardError):
                    sh.load(self.root, "train", "k07", study=STUDY)
        raw = sh._encoded(doc)
        variants = {"pretty": json.dumps(doc, indent=1).encode(),
                    "duplicate": raw.replace(b'{"key"', b'{"key":"k07","key"', 1),
                    "nan": raw.replace(b'"score":-0.25', b'"score":NaN'),
                    "infinity": raw.replace(b'"score":-0.25', b'"score":-Infinity'),
                    "big float": raw.replace(b'"score":-0.25', b'"score":1e999'),
                    "not utf8": raw.replace("合".encode(), b"\xff\xfe"),
                    "no newline": raw[:-1]}
        for name, blob in variants.items():
            with self.subTest(name):
                self.assertNotEqual(blob, raw)
                self.path().write_bytes(gzip.compress(blob, mtime=0))
                reason = {"duplicate": "duplicate", "nan": "non-finite",
                          "infinity": "non-finite"}.get(name, "")
                with self.assertRaisesRegex(sh.ShardError, reason):
                    sh.exists(self.root, "train", "k07", study=STUDY)

    def test_swapped_split_key_or_study_refused(self):
        sh.save(self.root, "train", "k07", PAYLOAD, study=STUDY)
        blob = self.path().read_bytes()
        for split, key in (("validation", "k07"), ("final", "k07"), ("train", "k08")):
            target = self.path(split, key)
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(blob)
            with self.subTest(split=split, key=key), self.assertRaisesRegex(
                    sh.ShardError, "bound to another"):
                sh.load(self.root, split, key, study=STUDY)
        with self.assertRaisesRegex(sh.ShardError, "bound to another"):
            sh.exists(self.root, "train", "k07", study=OTHER)

    def test_directory_and_symlink_targets_refused(self):
        self.path().mkdir(parents=True)
        for call in (sh.exists, sh.load):
            with self.assertRaisesRegex(sh.ShardError, "regular"):
                call(self.root, "train", "k07", study=STUDY)
        with self.assertRaisesRegex(sh.ShardError, "regular"):
            sh.save(self.root, "train", "k07", PAYLOAD, study=STUDY)
        self.assertTrue(self.path().is_dir())
        real = Path(self.tmp.name) / "elsewhere"
        sh.save(real, "smoke", "k07", PAYLOAD, study=STUDY)
        (self.root / "smoke").mkdir()
        try:
            os.symlink(real / "smoke/k07.json.gz", self.path("smoke"))
        except (OSError, NotImplementedError):
            self.skipTest("symbolic links unavailable")
        for call in (sh.exists, sh.load):
            with self.assertRaisesRegex(sh.ShardError, "regular"):
                call(self.root, "smoke", "k07", study=STUDY)
        with self.assertRaisesRegex(sh.ShardError, "regular"):
            sh.save(self.root, "smoke", "k07", PAYLOAD, study=STUDY)
        os.symlink(self.root / "missing.json.gz", self.path("smoke", "dangling"))
        with self.assertRaisesRegex(sh.ShardError, "regular"):
            sh.exists(self.root, "smoke", "dangling", study=STUDY)
        with self.assertRaisesRegex(sh.ShardError, "regular"):
            sh.save(self.root, "smoke", "dangling", PAYLOAD, study=STUDY)
        self.assertFalse((self.root / "missing.json.gz").exists())
        os.symlink(real / "smoke", self.root / "final")
        with self.assertRaisesRegex(sh.ShardError, "symbolic link"):
            sh.save(self.root, "final", "k09", PAYLOAD, study=STUDY)
        with self.assertRaisesRegex(sh.ShardError, "regular"):
            sh.load(self.root, "final", "k07", study=STUDY)
        self.assertFalse((real / "smoke/k09.json.gz").exists())

    def test_crash_before_publish_keeps_old_state(self):
        sh.save(self.root, "train", "old", PAYLOAD, study=STUDY)
        before = self.path(key="old").read_bytes()
        with patch.object(sh.os, "fsync", side_effect=OSError("disk gone")):
            with self.assertRaises(OSError):
                sh.save(self.root, "train", "new", PAYLOAD, study=STUDY)
        with patch.object(sh.os, "link", side_effect=OSError("power cut")):
            with self.assertRaises(OSError):
                sh.save(self.root, "train", "new", PAYLOAD, study=STUDY)
        self.assertFalse(sh.exists(self.root, "train", "new", study=STUDY))
        self.assertEqual(sorted(p.name for p in self.path().parent.iterdir()), ["old.json.gz"])
        self.assertEqual(self.path(key="old").read_bytes(), before)

    def test_concurrent_publish_race(self):
        real_link = os.link

        def racing(src, dst):
            real_link(src, dst)
            raise FileExistsError(dst)

        with patch.object(sh.os, "link", side_effect=racing):
            digest = sh.save(self.root, "train", "k07", PAYLOAD, study=STUDY)
        self.assertEqual(sh.load(self.root, "train", "k07", study=STUDY), PAYLOAD)

        def rival(src, dst):
            Path(dst).write_bytes(gzip.compress(b"rival", mtime=0))
            raise FileExistsError(dst)

        with patch.object(sh.os, "link", side_effect=rival), self.assertRaises(sh.ShardError):
            sh.save(self.root, "validation", "k07", PAYLOAD, study=STUDY)
        self.assertEqual(sh.save(self.root, "train", "k07", PAYLOAD, study=STUDY), digest)
        self.assertEqual(sorted(p.name for p in self.root.rglob("*.tmp")), [])

    def test_reuse_accepts_other_compression_of_identical_content(self):
        digest = sh.save(self.root, "train", "k07", PAYLOAD, study=STUDY)
        self.path().write_bytes(gzip.compress(self.raw(), compresslevel=1, mtime=12345))
        self.assertEqual(sh.save(self.root, "train", "k07", PAYLOAD, study=STUDY), digest)
        self.assertEqual(sh.load(self.root, "train", "k07", study=STUDY), PAYLOAD)

    def test_many_synthetic_shards(self):
        digests = set()
        for i in range(48):
            split = sh.SPLITS[i % 4]
            payload = {"seed": i, "mirror": i % 2 == 0, "values": [i / 7, -i, str(i)]}
            digests.add(sh.save(self.root, split, f"case-{i:02d}", payload, study=STUDY))
            self.assertEqual(sh.load(self.root, split, f"case-{i:02d}", study=STUDY), payload)
        self.assertEqual(len(digests), 48)


if __name__ == "__main__":
    unittest.main()

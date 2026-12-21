"""LAB-02 archive receiver: synthetic, offline accept and refuse cases. No real run data."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import shutil
import stat
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

from training.knight_search import arrays, evolution, fit, inputs, protocol as pr, receive as rc, shards
from training.tactical_clone.archive import encoded, stamp

LOG = "2026-12-20T00:00:00+00:00 ['smoke'] 合成日志\nsmoke manual seed=19 2/4 new\n".encode()


def sample():
    # Same synthetic fitness table as the fit tests: no student, layout or study file.
    choices = {k: [[(t * 91 + j) % 385 for j in range(13)] for t in range(24)]
               for k in pr.plan()["search"]}
    return dict(schema="knight.fitness.v1", plan=pr.PLAN_HASH, split="smoke",
                utilities=[[-150000000 + k * j for k in range(27)] for j in range(24)],
                source="4" * 64, codes=choices)


DATA = stamp(encoded(sample()))
MANIFESTS = dict(smoke=fit.manifest(DATA, "smoke"),
                 train=dict(fit.manifest(DATA, "train"), seeds=[29, 41], population=8,
                            generations=4, checkpoint_every=2))


def study(split):
    return stamp(encoded(MANIFESTS[split]))


def put(results, split, key, payload, at=None):
    (results / split / f"{key}.json.gz").unlink(missing_ok=True)
    shards.save(results, split, key, payload, study=at or study(split))


def close(results, split):
    """Rewrite finish and pilot receipts from the checkpoints on disk, as fit would."""
    cfg, every = MANIFESTS[split], MANIFESTS[split]["checkpoint_every"]
    winners = {}
    for prior in cfg["priors"]:
        winners[prior] = []
        for seed in cfg["seeds"]:
            blocks = [shards.load(results, split, fit.run_key(prior, seed, end), study=study(split))
                      for end in range(every, cfg["generations"] + 1, every)]
            winners[prior].append(dict(seed=seed, genes=blocks[-1]["next"]["best"],
                                       train_score=blocks[-1]["next"]["score"],
                                       checkpoints=[stamp(encoded(b)) for b in blocks]))
    final = dict(manifest=cfg, winners=winners)
    put(results, split, "finish", final)
    for path in (results / split).glob("passed-*.json.gz"):
        backend = path.name[len("passed-"):-len(".json.gz")]
        put(results, split, "passed-" + backend,
            dict(plan=pr.PLAN_HASH, source=cfg["source"], backend=backend, experiment=study(split),
                 validated=True, result=stamp(encoded(final))), pr.PLAN_HASH)


class Receive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.input = base / "input"
        shards.save(cls.input, "smoke", "fitness", sample(), study=pr.PLAN_HASH)
        cls.home = base / "home"
        results = cls.home / "results"
        # A real smoke phase on synthetic inputs, then a shrunken train schedule.
        cls.smoke = fit.fit(cls.input, results, "smoke", DATA, "python", log=lambda m: None)
        cfg = MANIFESTS["train"]
        for prior in cfg["priors"]:
            batch = arrays.Batch(inputs.cases(sample(), prior), "python")
            for seed in cfg["seeds"]:
                state = evolution.start(seed, cfg["population"])
                for end in (2, 4):
                    block = fit._continue(batch, state, 2, prior)
                    put(results, "train", fit.run_key(prior, seed, end), block)
                    state = block["next"]
        close(results, "train")
        (cls.home / "run-1766188800000000001.txt").write_bytes(LOG)
        (cls.home / "run-1766188800000000002.txt").write_bytes(LOG * 3)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.dir = Path(self._dir.name)
        self.count = 0

    def tearDown(self):
        self._dir.cleanup()

    def fresh(self, name):
        self.count += 1
        return self.dir / f"{name}-{self.count}"

    def tree(self):
        home = self.fresh("home")
        shutil.copytree(self.home, home)
        return home

    def export(self, home=None):
        """The notebook's export cell, verbatim in effect."""
        home = home or self.home
        out = self.fresh("lab02").with_suffix(".zip")
        with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED) as dst:
            for p in sorted([*home.glob("results/*/*.json.gz"), *home.glob("run-*.txt")]):
                dst.write(p, p.relative_to(home).as_posix())
        return out

    def files(self):
        with zipfile.ZipFile(self.export()) as z:
            return {n: z.read(n) for n in z.namelist()}

    def craft(self, entries, comment=b""):
        out = self.fresh("crafted").with_suffix(".zip")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED) as z:
                for name, data in entries:
                    z.writestr(name, data)
                z.comment = comment
        return out

    def take(self, archive, **kw):
        target = kw.pop("target", None) or self.fresh("received")
        digest = kw.pop("digest", None) or sha256(archive.read_bytes()).hexdigest()
        return rc.receive(archive, digest, target, manifests=kw.pop("manifests", MANIFESTS), **kw), target

    def refuse(self, archive, pattern, **kw):
        target = kw.setdefault("target", self.fresh("refused"))
        before = os.path.lexists(target)
        with self.assertRaisesRegex(rc.ReceiveError, pattern):
            self.take(archive, **kw)
        self.assertEqual(os.path.lexists(target), before)
        self.assertEqual([p for p in self.dir.iterdir() if ".receiving-" in p.name], [])

    def test_complete_archive_is_published_byte_exact_and_replays(self):
        archive = self.export()
        receipt, target = self.take(archive)
        self.assertEqual((target / "archive.zip").read_bytes(), archive.read_bytes())
        self.assertEqual((target / "receive.json").read_bytes(), encoded(receipt))
        for name, data in self.files().items():
            self.assertEqual((target / name).read_bytes(), data, name)
        self.assertTrue(receipt["complete"])
        self.assertFalse(receipt["declared_interrupted"])
        self.assertEqual(receipt["structure"], "verified")
        self.assertIn("not replayed", receipt["scores"])
        self.assertEqual(receipt["logs"], 2)
        self.assertEqual(len(receipt["entries"]), 6 + 2 + 12 + 1 + 2)
        self.assertEqual(receipt["splits"]["smoke"]["passed"], ["python"])
        self.assertEqual((receipt["splits"]["smoke"]["scheduled"], receipt["splits"]["train"]["scheduled"]),
                         (6, 12))
        self.assertEqual(len(receipt["verify"]), 2)
        published = {p: p.read_bytes() for p in target.rglob("*") if p.is_file()}
        # The numbers are judged only by the independent replay, which writes nothing.
        result = fit.fit(self.input, target / "results", "smoke", DATA, "python", verify=True,
                         log=lambda m: None)
        self.assertEqual(result, self.smoke)
        self.assertEqual({p: p.read_bytes() for p in target.rglob("*") if p.is_file()}, published)
        self.assertEqual([p for p in self.dir.iterdir() if ".receiving-" in p.name], [])

    def test_entry_order_does_not_matter(self):
        files = self.files()
        first, _ = self.take(self.craft(sorted(files.items())))
        second, _ = self.take(self.craft(sorted(files.items(), reverse=True)))
        self.assertEqual(first["entries"], second["entries"])
        self.assertEqual(first["splits"], second["splits"])

    def test_structure_is_not_a_score_replay(self):
        home = self.tree()
        results = home / "results"
        key = fit.run_key("clone", 19, 2)
        block = shards.load(results, "smoke", key, study=study("smoke"))
        block["evaluations"][1]["scores"][3] += 1
        put(results, "smoke", key, block)
        close(results, "smoke")
        receipt, target = self.take(self.export(home))
        self.assertEqual(receipt["structure"], "verified")
        self.assertIn("not replayed", receipt["scores"])
        with self.assertRaisesRegex(ValueError, "invalid checkpoint or fitness changed"):
            fit.fit(self.input, target / "results", "smoke", DATA, "python", verify=True, log=lambda m: None)

    def test_digest_target_and_source_file(self):
        archive = self.export()
        self.refuse(archive, "sha256 differs", digest="0" * 64)
        self.refuse(archive, "64 lowercase", digest=sha256(archive.read_bytes()).hexdigest().upper())
        empty = self.fresh("empty")
        empty.mkdir()
        self.refuse(archive, "already exists", target=empty)
        taken = self.fresh("file")
        taken.write_bytes(b"keep")
        self.refuse(archive, "already exists", target=taken)
        self.assertEqual(taken.read_bytes(), b"keep")
        _, target = self.take(archive)
        before = (target / "receive.json").read_bytes()
        self.refuse(archive, "already exists", target=target)
        self.assertEqual((target / "receive.json").read_bytes(), before)
        self.refuse(archive, "parent", target=self.dir / "missing" / "out")
        link = self.fresh("link")
        link.symlink_to(archive)
        self.refuse(link, "regular file")
        junk = self.fresh("junk")
        junk.write_bytes(b"not a zip at all, only text" * 4)
        self.refuse(junk, "readable ZIP")

    def test_interrupted_backup_must_be_declared_and_gap_free(self):
        home = self.tree()
        results = home / "results"
        shutil.rmtree(results / "train")
        for key in ("finish", "passed-python", *(fit.run_key(p, 19, e) for p in ("clone", "blind")
                                                 for e in (2, 4))):
            (results / "smoke" / f"{key}.json.gz").unlink(missing_ok=True)
        (results / "smoke" / f"{fit.run_key('clone', 19, 2)}.json.gz").write_bytes(
            (self.home / "results/smoke" / f"{fit.run_key('clone', 19, 2)}.json.gz").read_bytes())
        partial = self.export(home)
        self.refuse(partial, "incomplete")
        receipt, target = self.take(partial, interrupted=True)
        self.assertFalse(receipt["complete"])
        self.assertTrue(receipt["declared_interrupted"])
        self.assertEqual(receipt["splits"]["smoke"]["checkpoints"], 3)
        self.assertEqual(receipt["verify"], [])
        # A missing middle checkpoint is never a resumable backup.
        (results / "smoke" / f"{fit.run_key('manual', 19, 2)}.json.gz").unlink()
        self.refuse(self.export(home), "gap-free prefix", interrupted=True)
        # Smoke complete, train not started: also only as a declared backup.
        home = self.tree()
        shutil.rmtree(home / "results/train")
        self.refuse(self.export(home), "incomplete")
        receipt, _ = self.take(self.export(home), interrupted=True)
        self.assertTrue(receipt["splits"]["smoke"]["complete"])
        self.assertFalse(receipt["splits"]["train"]["complete"])
        # Logs alone from a failed first run are kept as a declared backup.
        receipt, _ = self.take(self.craft([("run-7.txt", LOG)]), interrupted=True)
        self.assertEqual((receipt["logs"], receipt["complete"]), (1, False))

    def test_train_needs_a_passed_pilot(self):
        home = self.tree()
        (home / "results/smoke/passed-python.json.gz").unlink()
        self.refuse(self.export(home), "passed pilot", interrupted=True)

    def test_registered_manifest_binds_every_shard(self):
        self.refuse(self.export(), "smoke/fit-manual-s19-g002: shard is bound to another",
                    manifests=rc.default_manifests())
        other = dict(MANIFESTS, train=dict(MANIFESTS["train"], seeds=[29]))
        self.refuse(self.export(), "outside the manifest schedule", manifests=other)
        extra = dict(MANIFESTS, smoke=dict(MANIFESTS["smoke"], note="x"))
        self.refuse(self.export(), "not a fit manifest", manifests=extra)

    def test_names_outside_the_schedule(self):
        files = self.files()
        for name in ("results/smoke/fit-manual-s20-g002.json.gz", "results/smoke/fit-manual-s19-g003.json.gz",
                     "results/smoke/fit-greedy-s19-g002.json.gz", "results/smoke/passed-gpu.json.gz",
                     "results/train/passed-python.json.gz", "results/smoke/fitness.json.gz",
                     "results/train/fit-manual-s29-g006.json.gz"):
            with self.subTest(name=name):
                self.refuse(self.craft([*files.items(), (name, files["results/smoke/finish.json.gz"])]),
                            "outside the manifest schedule")

    def test_unsafe_names_links_and_duplicates(self):
        files = self.files()
        for name in ("../run-1.txt", "/run-1.txt", "results/smoke/../finish.json.gz", "logs/run-1.txt",
                     "results\\smoke\\finish.json.gz", "results/validation/finish.json.gz",
                     "results/final/finish.json.gz", "results/smoke/x/finish.json.gz", "run-1a.txt",
                     "run-١.txt", "RUN-1.txt", "run-1.txt.gz", "results/smoke/finish.json",
                     "results/", "input/smoke/fitness.json.gz", "archive.zip", "receive.json"):
            with self.subTest(name=name):
                # ZipInfo normalizes Windows separators on construction. Preserve the
                # literal name on disk so this tests the same bad input on every OS.
                bad = zipfile.ZipInfo("placeholder")
                bad.filename = name
                archive = self.craft([*files.items(), (bad, LOG)])
                with zipfile.ZipFile(archive) as z:
                    self.assertEqual(z.infolist()[-1].orig_filename, name)
                self.refuse(archive, "unexpected entry")
        self.refuse(self.craft([*files.items(), ("run-1766188800000000001.txt", LOG)]), "duplicate")
        self.refuse(self.craft([*files.items(), ("results/smoke/FINISH.json.gz", LOG)]), "duplicate")
        link = zipfile.ZipInfo("run-5.txt")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        self.refuse(self.craft([*files.items(), (link, b"../../outside")]), "link or non-regular")
        folder = zipfile.ZipInfo("run-6.txt")
        folder.external_attr = (stat.S_IFDIR | 0o755) << 16 | 0x10
        self.refuse(self.craft([*files.items(), (folder, LOG)]), "link or non-regular")

    def test_damaged_or_padded_archives(self):
        files = self.files()
        stored = zipfile.ZipInfo("run-8.txt")
        stored.compress_type = zipfile.ZIP_STORED
        marker = b"unique synthetic marker line\n" * 4
        raw = bytearray(self.craft([*files.items(), (stored, marker)]).read_bytes())
        at = raw.find(marker)
        raw[at + 5] ^= 1
        bad = self.fresh("crc").with_suffix(".zip")
        bad.write_bytes(raw)
        self.refuse(bad, "corrupt entry")
        good = self.export().read_bytes()
        for label, blob in (("prefix", b"MZ" + bytes(64) + good), ("suffix", good + b"tail"),
                            ("cut", good[:-40])):
            path = self.fresh(label).with_suffix(".zip")
            path.write_bytes(blob)
            with self.subTest(label=label):
                self.refuse(path, "ZIP")
        self.refuse(self.craft(files.items(), comment=b"note"), "no comment")
        one = bytearray(self.craft([("run-1.txt", LOG)]).read_bytes())
        one[6] |= 1
        one[one.find(b"PK\x01\x02") + 8] |= 1
        locked = self.fresh("locked").with_suffix(".zip")
        locked.write_bytes(one)
        self.refuse(locked, "encrypted", interrupted=True)
        broken = dict(files)
        broken["results/train/finish.json.gz"] = b"\x1f\x8b" + bytes(40)
        self.refuse(self.craft(broken.items()), "train/finish: corrupt gzip")

    def test_sizes_bombs_and_log_text(self):
        files = self.files()
        self.refuse(self.craft([*files.items(), ("run-9.txt", b"")]), "unreasonable size")
        self.refuse(self.craft([*files.items(), ("run-9.txt", b"\xff\xfe log")]), "not UTF-8")
        self.refuse(self.craft([*files.items(), ("run-9.txt", b"a\0b")]), "binary log")
        self.refuse(self.craft([*files.items(), ("run-9.txt", bytes(2 << 20))]), "compression ratio")
        with patch.object(rc, "LOG_LIMIT", 100):
            self.refuse(self.craft([*files.items(), ("run-9.txt", os.urandom(101).hex().encode())]),
                        "unreasonable size")
        with patch.object(rc, "TOTAL_LIMIT", 1000):
            self.refuse(self.export(), "beyond limits")
        with patch.object(rc, "MAX_LOGS", 3):
            self.refuse(self.craft([*files.items(), *((f"run-{i}.txt", LOG) for i in range(2))]),
                        "beyond limits")
            self.refuse(self.craft([*files.items(), *((f"run-{i}.txt", LOG) for i in range(30))]),
                        "too many entries")
        with patch.object(rc, "ARCHIVE_LIMIT", 1000):
            self.refuse(self.export(), "archive size")

    def test_checkpoint_continuity_prior_and_closing_shards(self):
        def broken(change):
            home = self.tree()
            change(home / "results")
            return self.export(home)

        def other_seed(results):
            block = shards.load(results, "train", fit.run_key("manual", 29, 2), study=study("train"))
            batch = arrays.Batch(inputs.cases(sample(), "manual"), "python")
            put(results, "train", fit.run_key("manual", 41, 4),
                fit._continue(batch, block["next"], 2, "manual"))
            close(results, "train")
        self.refuse(broken(other_seed), "does not continue")

        def wrong_prior(results):
            key = fit.run_key("manual", 29, 2)
            put(results, "train", key, dict(shards.load(results, "train", key, study=study("train")),
                                            prior="clone"))
            close(results, "train")
        self.refuse(broken(wrong_prior), "not a checkpoint of this prior")

        def short(results):
            key = fit.run_key("blind", 41, 4)
            block = shards.load(results, "train", key, study=study("train"))
            block["evaluations"][1]["scores"].pop()
            put(results, "train", key, block)
            close(results, "train")
        self.refuse(broken(short), "scores must be 8 integers")

        def bad_genome(results):
            key = fit.run_key("blind", 29, 2)
            block = shards.load(results, "train", key, study=study("train"))
            block["evaluations"][1]["population"][0][0] = 9
            put(results, "train", key, block)
            close(results, "train")
        self.refuse(broken(bad_genome), "entries must be ints")

        def stale_finish(results):
            final = shards.load(results, "train", "finish", study=study("train"))
            final["winners"]["clone"][1]["train_score"] += 1
            put(results, "train", "finish", final)
        self.refuse(broken(stale_finish), "train: finish does not match")

        def unvalidated(results):
            receipt = shards.load(results, "smoke", "passed-python", study=pr.PLAN_HASH)
            put(results, "smoke", "passed-python", dict(receipt, validated=False), pr.PLAN_HASH)
        self.refuse(broken(unvalidated), "passed-python does not match")

        def early_finish(results):
            (results / "train" / f"{fit.run_key('blind', 41, 4)}.json.gz").unlink()
        self.refuse(broken(early_finish), "finish without every checkpoint", interrupted=True)

    def test_command_line(self):
        archive = self.export()
        digest = sha256(archive.read_bytes()).hexdigest()
        target = self.fresh("cli")
        out, err = StringIO(), StringIO()
        with patch.object(rc, "default_manifests", return_value=MANIFESTS), \
                redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(rc.main([str(archive), "--sha256", digest, "--into", str(target)]), 0)
            self.assertEqual(rc.main([str(archive), "--sha256", digest, "--into", str(target)]), 2)
        self.assertIn('"structure": "verified"', out.getvalue())
        self.assertIn("refused, nothing published: target already exists", err.getvalue())
        self.assertTrue((target / "receive.json").is_file())


if __name__ == "__main__":
    unittest.main()

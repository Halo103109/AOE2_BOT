"""Run the production Native and Audit on a locked, diagnostic-only pair. No fitting."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
from unittest import TestCase
from unittest.mock import patch

from pi_parallel.runner import Limits
from training.loop.protocol import encode, require

from opening_policy import archive, optimizer
from opening_policy.collection import Group, checksum
from opening_policy.integration import open_driver
from opening_policy.native import Audit, Native, _join, sources
from opening_policy.small_batch import first_batch
from opening_policy.treasury import FARM_MIXED


def _group(root):
    native, actor = Native.short_pair(root / "diagnostic-records")
    jobs = tuple(native.job(i, actor.version) for i in (0, 1))
    return Group(root, jobs, Limits(workers=1), plan=native.batch.digest,
                 phase="native-diagnostic-only", play=native, audit=Audit(native, actor))


def _files(root):
    return {p.relative_to(root).as_posix(): (p.stat().st_ino, p.stat().st_mtime_ns, checksum(p))
            for p in root.rglob("*") if p.is_file()}


def _report(root, rows):
    require(len(rows) == 2 and len(list((root / "attempts").iterdir())) == 1,
            "expected exactly two diagnostic jobs")
    left, right = rows
    require(left.receipt["match"] != right.receipt["match"], "duplicate session")
    for a, b in zip(left.receipt["diagnostic"]["seats"], right.receipt["diagnostic"]["seats"],
                    strict=True):
        require(a["seat"] == b["seat"] and
                [[actor, kind, [68-x, y]] for actor, kind, (x, y) in a["initial"]] == b["initial"],
                "not a physical mirror")
    expected = {r.receipt["seal"]["key"] + ".diagnostic.jsonl.gz" for r in rows}
    require({p.name for p in (root / "diagnostic-records").iterdir()} == expected,
            "foreign or missing trajectory")
    games = []
    for row in rows:
        data, r = row.receipt, row.resource
        seats = data["diagnostic"]["seats"]
        games.append(dict(reverse=row.position == 2, pid=r["pid"], proof=row.qualification,
                          match=data["match"], end=data["end"], seal=data["seal"],
                          record=data["record"], policy_summary=data["summary"],
                          seats=seats, rss=r["rss"], sampled_peak=r["sampled_peak"],
                          observed_ns=r["observed_ns"]-r["launch_ns"], worker_ns=r["end"]-r["start"]))
    return dict(training_eligible=False, workers=1, games=games)


def probe(root):
    require(not root.exists() and not root.is_symlink(), "use --verify for an existing diagnostic")
    group = _group(root)
    start = monotonic_ns()
    first = group.run()
    elapsed = monotonic_ns() - start
    original = _files(root)
    require(all(row.resource["pid"] != os.getpid() for row in first), "not a child process")
    again = _group(root).run()
    require(first == again == _group(root).verified() and _files(root) == original,
            "replayed or changed diagnostic")
    return dict(_report(root, again), recovered=len(again), relaunched=0,
                queue_ns=elapsed, unchanged_files=len(original))


class NativeDispatch(TestCase):
    def test_native_callback_full_chain_two_seats_recovery_and_faults(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "probe"
            proof = probe(root)
            self.assertEqual((proof["recovered"], proof["relaunched"]), (2, 0))
            g = _group(root)
            self.assertIs(type(g.worker.args[-1]), Native)
            self.assertIs(type(g.audit), Audit)
            self.assertIs(g.worker.args[-1], g.audit.native)
            self.assertIsNone(g.audit.native.review)
            row, other = g.verified()
            self.assertEqual([r.target for r in (row, other)], ["unresolved"] * 2)
            with self.assertRaisesRegex(ValueError, "never training"):
                sources((g,))
            job = g.jobs[0]
            ticket = _join(g.audit.native.batch, job, row.receipt["match"], None)
            seal = archive.Seal(**row.receipt["seal"])
            self.assertIs(type(ticket), archive.DiagnosticRegistration)
            ordinary = archive.Registration(**vars(ticket))
            self.assertNotEqual(ticket.key, ordinary.key)
            self.assertEqual(ticket.split, "diagnostic")
            with self.assertRaisesRegex(ValueError, "invalid sealed"):
                optimizer.Input(ticket, seal, row.qualification)
            with self.assertRaises(ValueError):
                archive.restore(g.audit.native.directory, ordinary, g.audit.before, expected=seal)

            # Audit the actual evidence again with a single corrupted or absent payment.
            for change in ("missing", "double", "wrong-price", "wrong-seat", "missing-unit", "reissue"):
                with self.subTest(change=change):
                    raw = deepcopy(row.receipt)
                    seat = raw["diagnostic"]["seats"][1]
                    if change == "missing":
                        seat["events"].pop(0)
                    elif change == "double":
                        seat["events"].append(seat["events"][0])
                    elif change == "wrong-price":
                        seat["events"][0]["cost"][0] -= 1
                    elif change == "wrong-seat":
                        seat["events"][2]["owner"] = 1
                    elif change == "missing-unit":
                        seat["villagers"].pop()
                    else:
                        seat["orders"].append(seat["orders"][0])
                    with self.assertRaises(ValueError):
                        g.audit(root / "played" / "1", 1, job, raw)

            # A verified seal alone cannot substitute for the archived episode or the parent.
            path = archive.location(g.audit.native.directory, ticket)
            held = path.rename(root / "held")
            with self.assertRaises((FileNotFoundError, ValueError)):
                _group(root).run()
            held.rename(path)
            (root / "qualified" / "1.json.gz").rename(root / "lost.gz")
            with self.assertRaisesRegex(ValueError, "HOLD"):
                _group(root).run()
            self.assertEqual(len(list((root / "attempts").iterdir())), 1)

    def test_only_the_fixed_pair_can_use_the_diagnostic_path(self):
        n, actor = Native.short_pair(Path("unused"))
        b = n.batch
        row = b.train[0]
        ordinary = first_batch(build=b.build, before=actor.version, seed=921, stream=27,
                               resample_seed=8, exposed=(), ttl=24, save_ticks=180,
                               exclusive=FARM_MIXED, diversions=True, survey=True)
        self.assertEqual([x.config["limit_s"] for x in (*ordinary.train, *ordinary.dev)], [5400]*16)
        self.assertEqual([x.config["limit_s"] for x in b.train], [27]*2)
        with patch("opening_policy.integration._construct", side_effect=AssertionError("launched")):
            for changed in (replace(b, build=ordinary.digest),
                            replace(b, train=(replace(row, seed=18), b.train[1])),
                            replace(b, train=ordinary.train[:2]),
                            replace(b, controls=replace(b.controls, ttl=25))):
                with self.assertRaises(ValueError):
                    open_driver(changed, changed.train[0], actor, expected=changed.digest, lookup=None)
            with self.assertRaises(ValueError):
                open_driver(ordinary, ordinary.train[0], actor, expected=ordinary.digest, lookup=None)
            with self.assertRaises(ValueError):
                open_driver(b, row, actor, expected=b.digest, lookup=lambda _: None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="new diagnostic directory, never a campaign root")
    mode.add_argument("--verify", type=Path, help="read original evidence without creating a game")
    args = parser.parse_args()
    if args.verify:
        root = args.verify.absolute()
        report = _report(root, _group(root).verified())
    elif args.output:
        report = probe(args.output.absolute())
    else:
        with TemporaryDirectory() as tmp:
            report = probe(Path(tmp).resolve() / "probe")
    print(encode(report).decode())


if __name__ == "__main__":
    main()

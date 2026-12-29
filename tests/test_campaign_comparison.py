"""Synthetic labels for checking arithmetic and pre-registration only."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
import json
from math import log, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from opening_policy.comparison import (Conditions, Fixture, Manifest, Played, Totals,
                                       compare, main, read_plan, read_result)


def schedule(n=2, split="dev", *, additional=False):
    conditions = Conditions("sim-v", "rules-v", "book-v", "base-v", "control-v",
                            "campaign-view-2", "greedy", 10800, 1)
    fixtures = tuple(Fixture(f"f{i}", f"map{i}", opponent, side, 10+i)
                     for i in range(n)
                     for opponent in (("economy", "pressure") if additional and i == 0 else ("pressure",))
                     for side in (False, True))
    return Manifest(conditions, "initial", "updated", split, fixtures, (("old", "seen"),), 21)


def played(plan, pairs):
    digest = plan.digest
    return [Played(digest, f"{i}-{arm}", f, plan.conditions, arm, outcome)
            for i, (f, pair) in enumerate(zip(plan.fixtures, pairs, strict=True))
            for arm, outcome in zip((plan.before, plan.after), pair, strict=True)]


def report(plan, pairs):
    return compare(plan, played(plan, pairs), expected=plan.digest)


BETTER = ("loss", "win")
WORSE = ("win", "loss")
SAME = ("win", "win")


class PairTests(TestCase):
    def test_all_natural_wins_can_still_have_worse_coverage(self):
        p = schedule(4)
        r = report(p, [SAME]*7 + [("win", "unresolved")])
        self.assertEqual(r.status, "review-timeouts")
        self.assertEqual(r.before, Totals(8, 0, 0, 0, 0))
        self.assertEqual(r.after, Totals(7, 0, 0, 1, 0))
        self.assertEqual(r.overall.before_natural, r.overall.after_natural)
        self.assertEqual((r.overall.delta, r.overall.worst, r.overall.best), (-.125, -.125, 0.))
        self.assertEqual(r.overall.discordant, 1)

    def test_denominator_includes_draw_and_unresolved_and_bounds_both_sides(self):
        p = schedule()
        r = report(p, [("unresolved", "win"), ("draw", "unresolved"), SAME, ("loss", "draw")])
        self.assertEqual((r.overall.before, r.overall.after), (.25, .5))
        self.assertEqual((r.overall.delta, r.overall.worst, r.overall.best), (.25, 0., .5))
        self.assertEqual(r.before, Totals(1, 1, 1, 1, 0))
        self.assertEqual(r.after, Totals(2, 1, 0, 1, 0))
        r = report(p, [("unresolved", "loss")]*2 + [SAME]*2)
        self.assertIsNone(r.overall.before_natural)
        self.assertEqual(r.overall.worst, -.5)

    def test_weights_follow_families_not_more_opponents_or_rows(self):
        p = schedule(additional=True)
        labels = [BETTER]*4 + [WORSE]*2
        r = report(p, labels)
        self.assertEqual(r.overall.changes, (("f0", 1.), ("f1", -1.)))
        self.assertEqual((r.overall.before, r.overall.after, r.overall.delta), (.5, .5, 0.))
        self.assertEqual(r.overall.method, "paired-family-percentile")
        self.assertEqual(dict(r.by_opponent)["economy"].delta, 1.)
        self.assertEqual(dict(r.by_opponent)["pressure"].delta, 0.)
        self.assertEqual(r, compare(p, reversed(played(p, labels)), expected=p.digest))
        self.assertEqual(r.status, "development-only")

    def test_missing_or_failure_blocks_all_rate_claims(self):
        p = schedule()
        rows = played(p, [SAME]*4)
        for bad in (rows[:-1], [replace(rows[0], outcome="failure"), *rows[1:]], []):
            r = compare(p, bad, expected=p.digest)
            self.assertIsNone(r.overall)
            self.assertFalse(r.by_opponent)
            self.assertEqual(r.status, "incomplete-or-failed")
            self.assertTrue(r.missing or r.before.failures)
            self.assertEqual(len(r.failed), r.before.failures + r.after.failures)

    def test_relabelled_openings_previous_partitions_or_no_mirror_rejected(self):
        p = schedule()
        fs = p.fixtures
        for config in (dict(fixtures=fs[:-1]), dict(fixtures=fs+fs[:1]), dict(after=p.before),
                       dict(fixtures=tuple(replace(f, opening="map0") for f in fs)),
                       dict(exposed=(("f1", "different"),)), dict(exposed=(("other", "map1"),)),
                       dict(split="train")):
            with self.assertRaises(ValueError):
                replace(p, **config)
        with self.assertRaises(ValueError):
            replace(fs[0], reverse=0)

    def test_frozen_conditions_and_identity_are_mandatory(self):
        p = schedule()
        rows = played(p, [SAME]*4)
        first = rows[0]
        for key in asdict(p.conditions):
            bad = {key: 2 if key in ("horizon", "seat") else "different"}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "conditions"):
                compare(p, [replace(first, conditions=replace(p.conditions, **bad)), *rows[1:]],
                        expected=p.digest)
        for row in (replace(first, policy="other"), replace(first, outcome="victory"),
                    replace(first, match=rows[1].match), replace(first, plan="tampered"),
                    replace(first, fixture=replace(first.fixture, stream=999)),
                    replace(first, fixture=replace(first.fixture, opponent="invented"))):
            with self.assertRaises(ValueError):
                compare(p, [row, *rows[1:]], expected=p.digest)
        with self.assertRaisesRegex(ValueError, "repeated"):
            compare(p, [*rows, replace(first, match="second")], expected=p.digest)
        with self.assertRaisesRegex(ValueError, "unregistered"):
            compare(replace(p, resample_seed=33), rows, expected=p.digest)

    def test_constant_family_effects_never_get_zero_width_and_never_auto_promote(self):
        for n, split, status in ((2, "test", "too-few-independent-families"),
                                 (32, "dev", "development-only"),
                                 (32, "test", "needs-independent-replication")):
            r = report(schedule(n, split), [BETTER] * (2*n))
            self.assertEqual(r.status, status)
            self.assertEqual(r.overall.method, "bounded-family-hoeffding")
            self.assertAlmostEqual(r.overall.interval95[0], max(-1., 1.-sqrt(2*log(40)/n)))
            self.assertEqual(r.overall.interval95[1], 1.)
        no_difference = report(schedule(32, "test"), [SAME] * 64)
        self.assertEqual(no_difference.status, "insufficient-evidence")
        self.assertLess(no_difference.overall.interval95[0], 0)

    def test_interval_reproducible_on_mixed_families(self):
        p = schedule(32, "test")
        rows = played(p, [BETTER]*36 + [SAME]*24 + [WORSE]*4)
        a = compare(p, rows, expected=p.digest)
        b = compare(p, reversed(rows), expected=p.digest)
        self.assertEqual(a, b)
        self.assertEqual(a.overall.delta, .5)
        self.assertEqual(a.status, "needs-independent-replication")
        self.assertLess(a.overall.interval95[0], .5)
        self.assertGreater(a.overall.interval95[1], .5)

    def test_exact_ten_percent_timeout_has_distinct_status_from_above_it(self):
        p = schedule(5)
        timeout = ("win", "unresolved")
        self.assertEqual(report(p, [timeout]+[SAME]*9).status, "development-only")
        self.assertEqual(report(p, [timeout]*2+[SAME]*8).status, "review-timeouts")

    def test_read_only_cli_and_json_contract(self):
        p = schedule()
        raw = json.dumps(asdict(p))
        rows = played(p, [BETTER]*4)
        self.assertEqual(read_plan(raw), p)
        self.assertEqual(read_result(json.dumps(asdict(rows[0]))), rows[0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read_plan('{"split":"test",' + raw[1:])
        with TemporaryDirectory() as root:
            path, results = Path(root)/"plan.json", Path(root)/"matches.jsonl"
            path.write_text(raw, encoding="utf8")
            lines = "\n".join(json.dumps(asdict(row)) for row in rows)
            results.write_text(lines, encoding="utf8")
            with redirect_stdout(StringIO()) as digest:
                self.assertEqual(main([str(path)]), 0)
            self.assertEqual(digest.getvalue().strip(), p.digest)
            args = [str(path), str(results), "--expected", p.digest]
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(main(args), 0)
            self.assertEqual(json.loads(output.getvalue())["overall"]["delta"], 1.)
            self.assertEqual(results.read_text(encoding="utf8"), lines)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(args[:2])
            results.write_text(lines.splitlines()[0], encoding="utf8")
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(main(args), 1)
            self.assertIsNone(json.loads(output.getvalue())["overall"])

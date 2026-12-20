"""LAB-02 search layout panel: determinism, isolation, refusals and real construction."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from training.tactical_clone import frozen_policy as fp, search_layouts as sl
from training.tactical_clone.archive import encoded, stamp

PANEL = sl.generate()
PLAN, OLD, _ = sl.legacy()


def split_rows(panel=PANEL):
    return {s: [r for f in panel["families"] if f["split"] == s for r in f["rows"]]
            for s in sl.SPLITS}


def refingerprint(panel):
    panel.pop("fingerprint")
    panel["fingerprint"] = stamp(encoded(panel))
    return panel


class Panel(unittest.TestCase):
    def test_deterministic_and_json_round_trip(self):
        again = sl.generate()
        self.assertEqual(again, PANEL)
        loaded = json.loads(json.dumps(PANEL))
        self.assertEqual(sl.check(loaded), split_rows())

    def test_counts_cells_and_copies(self):
        cells = {(r, s, d) for r in sl.SPEC["reach"] for s in sl.SPEC["screens"]
                 for d in sl.SPEC["delays"]}
        want = dict(train=2, validation=1, final=1)
        for split, rows in split_rows().items():
            fams = [f for f in PANEL["families"] if f["split"] == split]
            self.assertEqual(len(fams), want[split] * len(cells))
            self.assertEqual({tuple(f["cell"]) for f in fams}, cells)
            self.assertEqual({f["crew"] for f in fams}, set(sl.SPEC["crews"]))
            self.assertEqual(len(rows), 2 * len(fams))
            for f in fams:
                a, b = f["rows"]
                self.assertEqual((a[3], a[6]), (-b[3], -b[6] + 0.0))
                self.assertEqual(a[2:3] + a[4:6] + a[7:], b[2:3] + b[4:6] + b[7:])
                self.assertEqual(sl.canonical(a), sl.canonical(b))
                self.assertEqual(f["fingerprint"], stamp(encoded(sl.canonical(a))))
                self.assertTrue(f["family"].startswith(sl.SPLITS[split]))
        flat = [r for rows in split_rows().values() for r in rows]
        self.assertEqual(len({r[0] for r in flat}), len(flat))
        self.assertEqual(len({r[1] for r in flat}), len(flat))
        self.assertTrue(all(re.fullmatch(r"[a-z][0-9]+", r[0]) for r in flat))

    def test_screens_have_their_geometry(self):
        for f in PANEL["families"]:
            d, lane, vg, sx, sy = f["geometry"]
            screen = f["cell"][1]
            lo, hi = sl.SPEC["reach"][f["cell"][0]]
            self.assertTrue(lo <= d <= hi)
            if screen == "barrier":
                self.assertLess(sx, vg)
            elif screen == "bait":
                self.assertGreater(sx, vg)
            else:
                self.assertGreaterEqual(abs(sy), 1.5)

    def test_no_leak_and_unregistered_in_old_study(self):
        self.assertEqual(sl.audit(split_rows()), [])
        for rows in split_rows().values():
            for r in rows:
                self.assertEqual(fp.layout_split(r, PLAN), "unregistered")
                for old in (o for rows_ in OLD.values() for o in rows_):
                    self.assertGreaterEqual(sl.gap(r, old), sl.SPEC["min_gap"])
        self.assertEqual(PANEL["retired"], dict(holdout=[f"q{i}" for i in range(1, 7)],
                                                pilot=["p1", "p2"]))

    def test_never_reads_results_or_weights(self):
        opened = []
        real = Path.read_bytes

        def spy(path):
            opened.append(path.name)
            return real(path)
        with patch.object(Path, "read_bytes", spy):
            sl.check(sl.generate())
        self.assertEqual(set(opened), {"study-plan-v1.json", "pilot-plan-v1.json",
                                       "pilot2-plan-v1.json"})


class Leaks(unittest.TestCase):
    def assertLeak(self, splits, needle):
        bad = sl.audit(splits)
        self.assertTrue(any(needle in b for b in bad), bad)

    def test_mirror_or_seed_copy_across_splits(self):
        s = split_rows()
        s["validation"].append(s["train"].pop(1))
        self.assertLeak(s, "share id, seed or geometry")
        s = split_rows()
        copy = list(s["train"][0])
        copy[0], copy[1] = "s9990", 12345
        s["final"].append(copy)
        self.assertLeak(s, "share id, seed or geometry")

    def test_old_layouts(self):
        q1, t1, p1, q3 = OLD["holdout"][0], OLD["train"][0], OLD["pilot"][0], OLD["holdout"][2]
        cases = [("train", q1, "old holdout q1"), ("validation", t1, "old train t1"),
                 ("train", p1, "old pilot p1")]
        for split, row, needle in cases:
            s = split_rows()
            s[split].append(list(row))
            self.assertLeak(s, needle)
        near = ["x9990", 1, q3[2] + .125, -q3[3], q3[4], q3[5] - .125, -q3[6], 0, 9]
        s = split_rows()
        s["final"].append(near)
        self.assertLeak(s, "old holdout q3")
        s = split_rows()
        s["train"] += [list(r) for r in OLD["train"]]
        self.assertEqual(sl.audit(s), [])
        s["train"].append(t1[:1] + [t1[1] + 1] + t1[2:])  # an edited old row is not exempt
        self.assertLeak(s, "old train t1")

    def test_seed_reuse(self):
        s = split_rows()
        s["validation"][0] = s["validation"][0][:1] + [s["train"][0][1]] + s["validation"][0][2:]
        self.assertLeak(s, "share id, seed or geometry")
        s = split_rows()
        s["train"][0] = s["train"][0][:1] + [OLD["holdout"][0][1]] + s["train"][0][2:]
        self.assertLeak(s, "old holdout q1")

    def test_tampering(self):
        moved = deepcopy(PANEL)
        moved["families"][0]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            sl.check(moved)
        with self.assertRaisesRegex(ValueError, "regenerate"):
            sl.check(refingerprint(moved))
        edited = deepcopy(PANEL)
        edited["families"][1]["rows"][0][2] += .125
        with self.assertRaisesRegex(ValueError, "regenerate"):
            sl.check(refingerprint(edited))


class Access(unittest.TestCase):
    def test_purposes(self):
        s = split_rows()
        self.assertEqual(sl.rows(PANEL, "train"), s["train"])
        self.assertEqual(sl.rows(PANEL, "tune"), s["validation"])
        with self.assertRaises(PermissionError):
            sl.rows(PANEL, "final")
        with self.assertRaises(PermissionError):
            sl.rows(PANEL, "final", commit="0" * 64)
        self.assertEqual(sl.rows(PANEL, "final", commit=PANEL["fingerprint"]), s["final"])
        with self.assertRaisesRegex(ValueError, "unknown purpose"):
            sl.rows(PANEL, "validation")

    def test_guard(self):
        s = split_rows()
        self.assertEqual(sl.guard(s["train"][0], PANEL, "train"), "train")
        self.assertEqual(sl.guard(s["final"][0], PANEL, "final"), "final")
        self.assertEqual(sl.guard(OLD["train"][0], PANEL, "train"), "legacy_train")
        refused = [(s["train"][0], "tune"), (s["validation"][0], "train"),
                   (s["final"][0], "tune"), (OLD["train"][0], "tune"),
                   (OLD["holdout"][0], "train"), (OLD["pilot"][0], "final"),
                   (["s9990", 7, 9.0, 3.0, 3.0, 2.0, 0.0, 0, 9], "train")]
        for row, purpose in refused:
            with self.assertRaises(PermissionError, msg=(row[0], purpose)):
                sl.guard(row, PANEL, purpose)

    def test_redact_keeps_commitment(self):
        out = sl.redact(PANEL)
        for f, g in zip(out["families"], PANEL["families"]):
            self.assertEqual(f["fingerprint"], g["fingerprint"])
            self.assertEqual("rows" in f, g["split"] != "final")
        self.assertEqual(out["fingerprint"], PANEL["fingerprint"])
        with self.assertRaises(ValueError):
            sl.check(out)


class Specs(unittest.TestCase):
    def test_other_namespaces_stay_isolated(self):
        for name in ("lab02-probe-a", "lab02-probe-b"):
            spec = dict(deepcopy(sl.SPEC), namespace=name)
            panel = sl.generate(spec)
            self.assertNotEqual(panel["fingerprint"], PANEL["fingerprint"])
            self.assertEqual(sl.audit(split_rows(panel)), [])
            self.assertEqual(sl.check(panel), split_rows(panel))

    def test_wider_gap_records_exclusions(self):
        spec = dict(deepcopy(sl.SPEC), min_gap=0.75)
        panel = sl.generate(spec)
        near = [e for e in panel["excluded"] if e["reason"].startswith("near:")]
        self.assertGreater(len(near), sum(e["reason"].startswith("near:")
                                          for e in PANEL["excluded"]))
        self.assertEqual(sl.audit(split_rows(panel), min_gap=0.75), [])
        self.assertEqual(panel, sl.generate(spec))

    def test_bad_specs_refused(self):
        for change in (dict(per_cell=dict(train=2, validation=0, final=1)),
                       dict(per_cell=dict(train=2, validation=1)),
                       dict(min_gap=0.0625), dict(seeds=0), dict(crews=[4, 16]),
                       dict(riders=[0, 2])):
            with self.assertRaises(ValueError, msg=change):
                sl.generate(dict(deepcopy(sl.SPEC), **change))
        with self.assertRaisesRegex(ValueError, "no admissible"):
            sl.generate(dict(deepcopy(sl.SPEC), min_gap=20.0, attempts=3))


class Construction(unittest.TestCase):
    def test_every_row_builds_in_both_seats(self):
        n = sl.build(PANEL, conditions=[["heavy", "crew"], ["light", "empty"]])
        self.assertEqual(n, 2 * 2 * sum(len(r) for r in split_rows().values()))
        fams = [PANEL["families"][i] for i in (0, 1, 2)]
        self.assertEqual(sl.build(PANEL, riders=[1, 2], families=fams), 2 * 2 * 9 * 2 * 3)

    def test_envelope_matches_simulator_refusal(self):
        from sim import Rules
        half = Rules.load().types["town_center"].footprint / 2
        bad = ["s9990", 7, 6.0, 2.75, 4.5, 6.25, -0.75, 0, 9]
        self.assertEqual(sl.envelope(bad, PLAN, 4, half), "tc_footprint")
        with self.assertRaisesRegex(ValueError, "s9990"):
            sl.build(PANEL, conditions=[["heavy", "crew"]], families=[dict(rows=[bad])])
        for f in PANEL["families"]:
            self.assertIsNone(sl.envelope(f["rows"][0], PLAN, 4, half))


if __name__ == "__main__":
    unittest.main()

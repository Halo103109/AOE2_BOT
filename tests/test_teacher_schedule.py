"""Synthetic data only. No external workbook, compiler, network or installed game required."""
from contextlib import redirect_stdout
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import teacher_schedule as ts


def row(*values):
    return dict(zip("ABCDEFG"[:len(values)], map(str, values), strict=True))


def synthetic():
    return {
        "vill-numbers": [row(*ts.COLUMNS), row(0, 0, 0, 0, 0, 0, 0),
                         row(7, 0, 2, 1, 3, 1, 0), row(7, 35, 3, 1, 1, 2, 0),
                         row(7, 100, 1, 2, 1, 1, 2), row(10, 100, 3, 3, 1, 3, 0)],
        "build-order": [row(*ts.ORDER_COLUMNS), row("opaque-only", 42)],
        "positions": [row("test-slot", "maybe")],
        "civs": [row("test-side", "no")],
        "map-style": [row("test-style", "yes")],
        "map-type": [row("Type", "If True", "If False"), row("test-map", "yes", "maybe")],
        "options": [row("option", "value"), row("opaque-setting", "on")],
    }


def fixture():
    points, info = ts.parse_book(synthetic())
    return {"example": dict(points=points, source="local.xlsx", sha256="a"*64, **info)}


class ScheduleTests(unittest.TestCase):
    def test_counts_reorder_stone_and_gold_by_name(self):
        pts, meta = ts.parse_book(synthetic())
        self.assertEqual(pts[1].fixed(), {"food": 2, "wood": 1, "stone": 3, "gold": 1})
        self.assertEqual(tuple(pts[1].fixed()), ("food", "wood", "gold", "stone"))
        self.assertEqual([p.state for p in pts],
                         ["origin", "fixed", "transition", "requires_allocator", "fixed"])
        self.assertEqual(pts[3].unallocated, 2)
        for p in (pts[0], pts[2], pts[3]):
            self.assertRaises(ValueError, p.fixed)
        self.assertEqual(meta["selector_counts"], {"yes": 2, "no": 1, "maybe": 2})
        self.assertEqual(meta["opaque"]["build-order"], 1)
        self.assertEqual(meta["opaque"]["options"], 1)

    def test_interiors_are_rational_and_extrapolation_is_refused(self):
        pts, _ = ts.parse_book(synthetic())
        self.assertEqual(ts.lookup(pts, 7, 0), ("anchor", pts[1].counts()))
        self.assertEqual(ts.lookup(pts, 7, 35), ("anchor", pts[2].counts()))
        kind, amounts = ts.lookup(pts, 4, 0)
        self.assertEqual((kind, amounts["food"], sum(amounts.values())), ("interior", Fraction(8, 7), 4))
        kind, amounts = ts.lookup(pts, 7, 7)
        self.assertEqual((kind, amounts["food"], sum(amounts.values())), ("interior", Fraction(11, 5), 7))
        self.assertEqual(ts.lookup(pts, 8, 100)[1]["unallocated"], Fraction(4, 3))
        for v, a in ((5, 5), (8, 50), (20, 100), (7, 200)):
            self.assertEqual(ts.lookup(pts, v, a), ("off_path", None))
        for v, a in ((True, 0), (3, False), (1, -1), (3.1, 0), (5, 301)):
            self.assertRaises(ValueError, ts.lookup, pts, v, a)

    def test_shape_and_unit_errors_are_not_repaired(self):
        for col, value in (("A", "7.0"), ("B", "301"), ("F", "-1"), ("E", "2"),
                           ("G", ""), ("D", " 1"), ("B", True), ("Z", "extra")):
            tabs = synthetic()
            tabs["vill-numbers"][2][col] = value
            with self.subTest(column=col, value=value):
                self.assertRaises(ValueError, ts.parse_book, tabs)
        bad = (row(7, 0, 2, 1, 3, 1, 0), row(6, 35, 2, 1, 2, 1, 0), row(8, 35, 3, 1, 3, 1, 0))
        for item in bad:
            tabs = synthetic()
            tabs["vill-numbers"][3] = item
            self.assertRaises(ValueError, ts.parse_book, tabs)
        self.assertRaises(ValueError, ts.parse_points, [row(*ts.COLUMNS)])
        self.assertRaises(ValueError, ts.Point, 1, 0, True, 0, 0, 0, 0)
        for tab, key in (("vill-numbers", "E"), ("build-order", "C"), ("map-type", "B"),
                         ("positions", "B"), ("options", "A")):
            tabs = synthetic()
            tabs[tab][0][key] = "unexpected"
            self.assertRaises(ValueError, ts.parse_book, tabs)
        self.assertRaises(ValueError, ts.parse_book, dict(synthetic(), unknown=[]))

    def test_projection_retains_unknowns_without_copying_orders(self):
        books = fixture()
        public, private = ts.coverage(books), ts.projection(books)
        self.assertEqual(public["interpreted_build_orders"], 0)
        self.assertEqual(public["counts"]["anchors"], 5)
        self.assertEqual(public["counts"]["age_segments"], 2)
        self.assertEqual(public["counts"]["count_segments"], 2)
        self.assertEqual(private["books"]["example"]["points"][3]["unallocated"], 2)
        for token in ("opaque-only", "opaque-setting", "test-slot", "test-side"):
            self.assertNotIn(token, json.dumps(private))
        books["duplicate"] = books["example"]
        self.assertEqual(len(ts.unique_fixed(books)), 2)
        self.assertEqual(ts.coverage(books)["counts"]["fixed"], 4)

    def test_empty_changed_and_rebound_inputs_are_rejected_without_restore(self):
        with TemporaryDirectory() as tmp, patch.object(ts.audit, "urlopen", side_effect=AssertionError):
            base = Path(tmp)
            self.assertRaises(FileNotFoundError, ts.read_locked, base)
            folder = base/ts.LOCKS["alpha"][0]
            folder.mkdir()
            (folder/"readme.md").write_bytes(b"unaudited")
            self.assertRaises(ValueError, ts.read_locked, base)
            manifest = json.loads(ts.audit.MANIFEST.read_bytes())
            manifest["builder"]["alpha"]["commit"] = "a"*40
            lock = base/"rebound.json"
            lock.write_text(json.dumps(manifest), encoding="utf8")
            with patch.object(ts.audit, "MANIFEST", lock):
                self.assertRaises(ValueError, ts.read_locked, base)
        with patch.dict(ts.sys.modules, {"sim": object()}):
            self.assertRaises(ValueError, ts.pinned)

    def test_private_output_guard_replay_and_no_clobber(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with patch.object(ts, "ROOT", root), patch.object(ts, "WORK", root/"build/probe"):
                payload = {"schedule": ts.projection(fixture())}
                for bad in ("", "../private", "absolute/path", "C:/unsafe", "abc.csv", "a"*49):
                    self.assertRaises(ValueError, ts.materialize, bad, payload)
                ts.materialize("trial", payload)
                ts.materialize("trial", payload, check=True)
                self.assertRaises(FileExistsError, ts.materialize, "trial", payload)
                self.assertRaises(ValueError, ts.materialize, "trial", {"schedule": {}}, check=True)
            with patch.object(ts, "ROOT", root), patch.object(ts, "WORK", root/"outside"):
                self.assertRaises(ValueError, ts.materialize, "bad", {})

    def test_cli_emits_only_aggregate_statistics(self):
        with patch.object(ts, "read_locked", return_value=fixture()), redirect_stdout(StringIO()) as text:
            ts.main([])
        self.assertNotIn("local.xlsx", text.getvalue())
        self.assertNotIn("opaque-only", text.getvalue())
        result = json.loads(text.getvalue())
        self.assertFalse(result["training_eligible"])
        self.assertEqual(result["coverage"]["unique_fixed"], 2)
        self.assertNotIn("simulation", result)
        self.assertNotIn("points", result)

    def test_components_issue_real_gather_orders_and_reconcile_each_resource(self):
        point = ts.Point(7, 0, 2, 1, 3, 1, 0)
        info, details = ts.probe([point])
        self.assertEqual(info["counts"]["ledger_checks"], 4)
        self.assertEqual(info["counts"]["accepted"], 28)
        self.assertEqual(info["counts"]["active_goods_without_delivery"], 0)
        self.assertEqual(info["details_sha256"], ts.audit.summary(details))
        for pair in details[0]["trials"]:
            self.assertEqual(pair["schedule"]["quota"], point.fixed())
            for tag in ("default", "schedule"):
                arm = pair[tag]
                self.assertTrue(arm["delivered"])
                self.assertGreater(arm["first_delivery_tick"], 0)
                self.assertEqual(len([e for e in arm["events"] if e["event"] == "accepted"]), 7)
                self.assertFalse(any(e["event"] == "rejected" for e in arm["events"]))
        for p in (ts.Point(5, 50, 0, 0, 0, 5, 0), ts.Point(6, 100, 0, 0, 0, 5, 1)):
            self.assertRaises(ValueError, ts.probe, [p])

    def test_public_receipt_uses_verified_tree_counts_not_training_data(self):
        result = json.loads(ts.RECEIPT.read_bytes())
        lock = json.loads(ts.audit.MANIFEST.read_bytes())
        script = Path(ts.__file__).read_text(encoding="utf8")
        self.assertEqual(result["driver_sha256"], sha256(script.encode()).hexdigest())
        for revision, meta in result["inputs"].items():
            source = lock["builder"][revision]
            self.assertEqual(meta["commit"], source["commit"])
            self.assertEqual(meta["tree_sha256"], ts.audit.summary(source["files"]))
        counts = result["coverage"]["counts"]
        self.assertEqual(sum(counts[k] for k in ("origin", "fixed", "requires_allocator", "transition")),
                         counts["anchors"])
        self.assertEqual(counts["anchors"], sum(p["allocation_points"]
                         for p in lock["builder_observed"]["playbooks"].values()))
        sim = result["simulation"]
        self.assertEqual((sim["core"], sim["commit"]), (ts.CORE_DIGEST, ts.CORE))
        self.assertEqual(sim["counts"]["paired_trials"], result["coverage"]["unique_fixed"]*2)
        self.assertFalse(result["training_eligible"])


if __name__ == "__main__":
    unittest.main()

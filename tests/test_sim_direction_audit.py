"""Synthetic unit tests for tools.sim_direction_audit (stdlib only)."""
import ast
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from tools import sim_direction_audit as audit

RULES = "a" * 64


def _mode(still, toward, away, cross_a, cross_b, dis):
    return {"damage_branches": dict(still=still, toward=toward, away=away, cross_a=cross_a, cross_b=cross_b),
            "motion_disagreements": dis}


def _row(shooter="archer", gap=4.0, hz=10, accurate=8, legacy=None, swept=None, **kw):
    return dict(shooter=shooter, target="spearman", gap=gap, hz=hz, first_seed=0, releases_per_mode=10,
                accurate=accurate, spread=0.5, legacy=legacy or _mode(10, 0, 0, 0, 0, 0),
                swept=swept or _mode(9, 4, 3, 2, 2, 3)) | kw


def _doc(rows, **kw):
    return dict(schema="sim.motion.v1", calibrated=False, rules=RULES,
                directions_share_launch=True, rows=rows) | kw


def _pair():
    r1 = _row("archer", 4, 10, 8, _mode(10, 0, 0, 0, 0, 0), _mode(9, 5, 4, 3, 3, 4))
    r2 = _row("skirm", 4.0, 20, 6, _mode(6, 2, 1, 1, 1, 2), _mode(6, 3, 3, 2, 2, 1))
    r3 = _row("archer", 4.0, 20, 8, _mode(8, 3, 2, 2, 1, 3), _mode(8, 10, 10, 9, 9, 2))
    r4 = _row("skirm", 4.0, 10, 6, _mode(6, 1, 1, 0, 0, 2), _mode(6, 0, 0, 0, 0, 0))
    return _doc([r3, r1]), _doc([r2, r4])


class DirectionAuditTests(unittest.TestCase):
    def test_aggregate_order_independent_and_compact(self):
        d1, d2 = _pair()
        rep = audit.summarize([d1, d2])
        self.assertEqual(rep, audit.summarize([d2, _doc(list(reversed(d1["rows"])))]))
        self.assertEqual((rep["inputs"]["files"], rep["inputs"]["seed_range"]), (2, [0, 9]))
        self.assertEqual((rep["dimensions"]["shooters"], rep["dimensions"]["gaps"], rep["dimensions"]["hz"]),
                         (["archer", "skirm"], [4.0], [10, 20]))
        lg = rep["launch_groups"]
        self.assertEqual((lg["per_row_per_mode"], lg["per_hz_per_mode"], lg["total_per_mode"]), (10, 20, 40))
        self.assertTrue(lg["directions_share_launch"] and not lg["independent_direction_launches"])
        self.assertEqual(rep["disagreements"], {"legacy": {"total": 7, "by_hz": {"10": 2, "20": 5}},
                                                "swept": {"total": 7, "by_hz": {"10": 4, "20": 3}}})
        self.assertEqual((len(rep["table"]["columns"]), [r[:3] for r in rep["table"]["rows"]]),
                         (16, [["archer", 4.0, 10], ["archer", 4.0, 20], ["skirm", 4.0, 10], ["skirm", 4.0, 20]]))
        self.assertFalse(any(w in json.dumps(rep, allow_nan=False).lower() for w in ("win_rate", "winrate", "hit_rate")))

    def test_rejections(self):
        bad = [
            [], [_doc([])], [_doc([_row()], schema="v2")], [_doc([_row()], calibrated=True)],
            [_doc([_row()], calibrated=0)], [_doc([_row()], directions_share_launch=False)],
            [_doc([_row()], directions_share_launch=1)], [_doc([_row()], rules="A" * 64)],
            [_doc([_row()], rules="a" * 63)], [_doc([_row()]), _doc([_row(hz=20)], rules="b" * 64)],
            [_doc([_row(gap=float("nan"))])], [_doc([_row(spread=float("inf"))])], [_doc([_row(gap=0)])],
            [_doc([_row(gap=True)])], [_doc([_row(hz=True)])], [_doc([_row(first_seed=False)])],
            [_doc([_row(releases_per_mode=True)])], [_doc([_row(accurate=True)])], [_doc([_row(accurate=11)])],
            [_doc([_row(first_seed=-1)])], [_doc([_row(hz=10.0)])], [_doc([_row(shooter=" ")])],
            [_doc([_row(gap=4), _row(gap=4.0)])], [_doc([_row(hz=10), _row(hz=20, target="knight")])],
            [_doc([_row(hz=10), _row(hz=20, first_seed=1)])], [_doc([_row(hz=10), _row(hz=20, releases_per_mode=8)])],
            [_doc([_row(hz=10), _row(hz=20, spread=0.6)])], [_doc([_row("archer", 4, 10), _row("skirm", 6, 20)])],
            [_doc([{k: v for k, v in _row().items() if k != "legacy"}])],
            [_doc([_row(swept=_mode(10, 5, 2, 2, 2, 2))])], [_doc([_row(swept=_mode(0, 1, 1, 0, 0, 3))])],
            [_doc([_row(swept=_mode(0, 10, 10, 9, 9, 3))])], [_doc([_row(swept=_mode(0, True, 0, 0, 0, 1))])],
            [_doc([_row(swept=_mode(0, 1, 0, 0, 0, True))])], [_doc([_row(swept=_mode(11, 0, 0, 0, 0, 0))])],
            [_doc([_row(swept={"damage_branches": dict(still=0, toward=0, away=0, cross_a=0), "motion_disagreements": 0})])],
            [_doc([_row(swept={"damage_branches": dict(still=0, toward=0, away=0, cross_a=0, cross_b=0, x=0), "motion_disagreements": 0})])],
        ]
        for docs in bad:
            with self.subTest(docs=docs), self.assertRaises(ValueError):
                audit.summarize(docs)

    def test_cli_readonly_no_paths_and_stdlib_only(self):
        d1, d2 = _pair()
        with tempfile.TemporaryDirectory() as folder:
            p1, p2 = Path(folder) / "secret_a.json", Path(folder) / "secret_b.json"
            p1.write_text(json.dumps(d1), encoding="utf-8")
            p2.write_text(json.dumps(d2), encoding="utf-8")
            before = {p: p.read_bytes() for p in Path(folder).iterdir()}
            outs = []
            for argv in ([str(p1), str(p2)], [str(p2), str(p1)]):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    audit.main(argv)
                outs.append(buf.getvalue())
            self.assertEqual(outs[0], outs[1])
            self.assertNotIn("secret_", outs[0])
            self.assertNotIn(Path(folder).name, outs[0])
            self.assertEqual({p: p.read_bytes() for p in Path(folder).iterdir()}, before)
            bad = Path(folder) / "nan.json"
            bad.write_text(json.dumps(_doc([_row()])).replace("0.5", "NaN"), encoding="utf-8")
            with self.assertRaises(ValueError):
                audit._read(bad)
        tree = ast.parse(Path(audit.__file__).read_text(encoding="utf-8"))
        mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        mods |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertTrue(mods <= {"argparse", "json", "math", "pathlib"}, mods)


if __name__ == "__main__":
    unittest.main()

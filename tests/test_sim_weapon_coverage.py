"""Synthetic checks for the weapon coverage counter. No local cache, sim package or game needed."""
import ast
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from tools import sim_weapon_coverage as coverage

SOURCE = Path(coverage.__file__)


def unit(uid, reload_s, delay):
    return dict(id=uid, reload_s=reload_s, attack_delay_s=delay)


def fixture():
    cache = {"units": {
        "1": unit(1, 2.0000000298, 0.5),    # float32 noise, verified nonzero windup
        "2": unit(2, 1.5, 0.0),             # explicit zero
        "3": unit(3, 3.0, None),            # unknown delay, simulator assumed zero
        "4": unit(4, 2.0, 0.25),            # reload and windup both disagree
        "5": unit(5, 9.0, None),            # unarmed, must be ignored
        "7": unit(8, 1.0, 0.0),             # misaligned id
    }}
    rules = {"types": {
        "alpha": dict(attack=6, reload=2.0, windup=0.5),
        "bravo": dict(attack=3, reload=1.5, windup=0.0),
        "charlie": dict(attack=4, reload=3.0, windup=0.0),
        "delta": dict(attack=5, reload=2.5, windup=0.0),
        "echo": dict(attack=0, reload=9.0, windup=0.0),
        "foxtrot": dict(attack=2, reload=1.0, windup=0.0),
        "golf": dict(attack=1, reload=1.0, windup=0.0),
    }}
    lookup = {
        "types": {
            "alpha": dict(form_id=1, notes=["splash_omitted", "splash_omitted"]),
            "bravo": dict(form_id=2, notes=["continuous_stream_as_one_aimed_projectile"]),
            "charlie": dict(form_id=3, notes=["no_animation_delay_assumed_zero"]),
            "delta": dict(form_id=4, notes=["fire_stream_as_one_aimed_projectile", "splash_omitted"]),
            "echo": dict(form_id=5, notes=[]),
            "foxtrot": dict(form_id=7, notes=[]),
        },
        "excluded_units": {"10": "area damage", "11": "continuous fire", "12": "area damage"},
    }
    return cache, rules, lookup


EXPECTED = dict(
    attacking_types=6, unlinked_types=2, distinct_reloads=5, reload_mismatches=1,
    attack_delay=dict(nonzero=2, explicit_zero=1, unknown=1), windup_verified=2, windup_mismatches=1,
    splash_omitted=2, continuous_stream_approximations=2,
    excluded_units={"area damage": 2, "continuous fire": 1},
)


class WeaponCoverageTests(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(coverage.summarize(*fixture()), EXPECTED)

    def test_unknown_delay_is_never_verified(self):
        cache, rules, lookup = fixture()
        for key in ("1", "2", "4"):
            cache["units"][key]["attack_delay_s"] = None
        report = coverage.summarize(cache, rules, lookup)
        self.assertEqual(report["attack_delay"], dict(nonzero=0, explicit_zero=0, unknown=4))
        self.assertEqual((report["windup_verified"], report["windup_mismatches"]), (0, 0))

    def test_aggregates_only(self):
        report = coverage.summarize(*fixture())
        text = json.dumps(report, allow_nan=False)
        for name in fixture()[1]["types"]:
            self.assertNotIn(name, text)
        keys = [k for k in report] + list(report["attack_delay"])
        self.assertTrue(all(k == k.lower() and k.isascii() for k in keys))

    def test_empty_inputs(self):
        report = coverage.summarize({"units": {}}, {"types": {}}, {"types": {}})
        self.assertEqual(report["attacking_types"], 0)
        self.assertEqual(report["excluded_units"], {})

    def test_cli_reads_utf8_and_prints_json(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for label, payload in zip(("cache", "rules", "lookup"), fixture()):
                path = Path(folder) / f"{label}.json"
                path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                paths += [f"--{label}", str(path)]
            before = {p: p.read_bytes() for p in Path(folder).iterdir()}
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                coverage.main(paths)
            self.assertEqual(json.loads(out.getvalue()), EXPECTED)
            self.assertEqual({p: p.read_bytes() for p in Path(folder).iterdir()}, before)

    def test_no_simulator_or_local_paths(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        modules = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        modules |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertTrue(modules <= {"argparse", "collections", "json", "pathlib"}, modules)


if __name__ == "__main__":
    unittest.main()

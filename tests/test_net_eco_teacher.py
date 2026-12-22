"""Synthetic unit tests for tools.net_eco_teacher. No external files or network."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import net_eco_teacher as teacher
from tools import teacher_schedule as schedule


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf8")
    return path


def _point_dict(villagers: int, age_status: int, food: int, wood: int, stone: int, gold: int, unallocated: int = 0) -> dict[str, int]:
    # Point positional order is (V, A, F, W, S, G, U) — stone before gold.
    return asdict(schedule.Point(villagers, age_status, food, wood, stone, gold, unallocated))


class NetEcoTeacherTests(unittest.TestCase):
    def test_to_shares_largest_remainder_exact_and_deterministic_tiebreak(self) -> None:
        # 200/7=(28,4), 100/7=(14,2), 100/7=(14,2), 300/7=(42,6) -> +1 stone, +1 food.
        self.assertEqual(teacher.to_shares([2, 1, 1, 3]), [29, 14, 14, 43])
        # Three-way remainder tie breaks in canonical [food, wood, gold, stone] order.
        self.assertEqual(teacher.to_shares([1, 1, 1, 0]), [34, 33, 33, 0])
        self.assertEqual(teacher.to_shares([0, 1, 1, 1]), [0, 34, 33, 33])
        self.assertEqual(teacher.to_shares([1, 0, 1, 1]), [34, 0, 33, 33])
        # Exact divisions and single-resource edge cases.
        self.assertEqual(teacher.to_shares([1, 0, 0, 0]), [100, 0, 0, 0])
        self.assertEqual(teacher.to_shares([0, 0, 0, 5]), [0, 0, 0, 100])
        self.assertEqual(teacher.to_shares([1, 1, 1, 1]), [25, 25, 25, 25])
        # Exact integer arithmetic even for large worker counts where floats lose precision.
        self.assertEqual(teacher.to_shares([10**18, 10**18, 10**18, 0]), [34, 33, 33, 0])

        rng = random.Random(60)
        for _ in range(200):
            counts = [rng.randint(0, 120) for _ in range(4)]
            if sum(counts) == 0:
                counts[rng.randrange(4)] = 1
            shares = teacher.to_shares(counts)
            self.assertEqual(len(shares), 4)
            self.assertTrue(all(type(v) is int and 0 <= v <= 100 for v in shares))
            self.assertEqual(sum(shares), 100)
            # Zero-count resources never receive a positive rounded share.
            for count, share in zip(counts, shares, strict=True):
                if count == 0:
                    self.assertEqual(share, 0)

        for bad in ([], [1, 2, 3], [1, 2, 3, 4, 5], [0, 0, 0, 0], [-1, 2, 0, 0],
                    [True, 1, 0, 0], [1.0, 1, 0, 0], "1234", b"1234", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                teacher.to_shares(bad)  # type: ignore[arg-type]

    def test_reads_worker_clone_labels_file_and_run_dir(self) -> None:
        payload = {
            "goods": ["food", "wood", "gold", "stone"],
            "source": "public Builder plan anchors",
            "rows": [
                {"state": {"age": 3, "villagers": 10, "plan": "plan-b"}, "counts": [4, 3, 2, 1]},
                {"state": {"age": 1, "villagers": 7, "plan": "plan-a"}, "counts": [2, 1, 1, 3]},
                {"state": {"age": 4, "villagers": 3, "plan": "plan-a"}, "counts": [1, 1, 1, 0]},
            ],
        }
        expected = [
            {"source": "strategy-builder:plan-a", "age": 1, "workers": 7, "shares": [29, 14, 14, 43]},
            {"source": "strategy-builder:plan-a", "age": 4, "workers": 3, "shares": [34, 33, 33, 0]},
            {"source": "strategy-builder:plan-b", "age": 3, "workers": 10, "shares": [40, 30, 20, 10]},
        ]
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "worker-clone-01"
            run_dir.mkdir()
            labels_file = _write_json(run_dir / "labels.json", payload)
            self.assertEqual(teacher.examples(labels_file), expected)
            self.assertEqual(teacher.examples(str(labels_file)), expected)
            self.assertEqual(teacher.examples(run_dir), expected)

    def test_reads_schedule_json_reorders_stone_gold_and_skips_non_fixed(self) -> None:
        # Stone=3, Gold=1 in Point -> shares order must be [food, wood, gold, stone].
        payload = {
            "schema": "local-schedule-v1",
            "age_scale": 100,
            "books": {
                "plan-b": {
                    "points": [
                        _point_dict(0, 0, 0, 0, 0, 0, 0),       # origin -> skip
                        _point_dict(7, 35, 3, 1, 1, 2, 0),      # transition -> skip
                        _point_dict(7, 100, 1, 2, 1, 1, 2),     # requires_allocator -> skip
                        _point_dict(10, 200, 4, 3, 1, 2, 0),    # fixed: stone=1, gold=2 -> [40,30,20,10]
                    ],
                },
                "plan-a": {
                    "points": [
                        _point_dict(7, 0, 2, 1, 3, 1, 0),       # fixed: stone=3, gold=1 -> [29,14,14,43]
                        _point_dict(3, 300, 1, 1, 0, 1, 0),     # fixed imperial: [34,33,33,0]
                    ],
                },
            },
        }
        expected = [
            {"source": "strategy-builder:plan-a", "age": 1, "workers": 7, "shares": [29, 14, 14, 43]},
            {"source": "strategy-builder:plan-a", "age": 4, "workers": 3, "shares": [34, 33, 33, 0]},
            {"source": "strategy-builder:plan-b", "age": 3, "workers": 10, "shares": [40, 30, 20, 10]},
        ]
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "preliminary"
            run_dir.mkdir()
            sched_file = _write_json(run_dir / "schedule.json", payload)
            self.assertEqual(teacher.examples(sched_file), expected)
            self.assertEqual(teacher.examples(run_dir), expected)

    def test_reads_apprentice_points_json_and_preserves_conflicting_contexts(self) -> None:
        # Two distinct quotas sharing (age=1, workers=10) are both retained.
        payload = [
            _point_dict(10, 0, 2, 8, 0, 0, 0),
            _point_dict(7, 0, 2, 1, 3, 1, 0),   # stone=3, gold=1
            _point_dict(10, 0, 8, 2, 0, 0, 0),
        ]
        expected = [
            {"source": "apprentice-quota:unique-fixed", "age": 1, "workers": 7, "shares": [29, 14, 14, 43]},
            {"source": "apprentice-quota:unique-fixed", "age": 1, "workers": 10, "shares": [20, 80, 0, 0]},
            {"source": "apprentice-quota:unique-fixed", "age": 1, "workers": 10, "shares": [80, 20, 0, 0]},
        ]
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "quota-run"
            run_dir.mkdir()
            points_file = _write_json(run_dir / "points.json", payload)
            self.assertEqual(teacher.examples(points_file), expected)
            self.assertEqual(teacher.examples(run_dir), expected)

    def test_reads_locked_builder_cache_without_network(self) -> None:
        fake_books = {
            "ff-arabia-archer": {
                "points": (
                    schedule.Point(0, 0, 0, 0, 0, 0, 0),
                    schedule.Point(7, 0, 2, 1, 3, 1, 0),   # stone=3, gold=1
                    schedule.Point(7, 50, 3, 2, 1, 1, 0),  # transition -> skipped
                ),
            }
        }
        with (
            TemporaryDirectory() as tmp,
            patch.object(teacher.audit, "urlopen", side_effect=AssertionError("network forbidden")),
            patch.object(teacher.schedule, "read_locked", return_value=fake_books) as read_locked,
        ):
            root = Path(tmp)
            for subdir, _, _ in schedule.LOCKS.values():
                (root / subdir).mkdir()
            got = teacher.examples(root)
            read_locked.assert_called_once_with(root)
            self.assertEqual(
                got,
                [{"source": "strategy-builder:ff-arabia-archer", "age": 1, "workers": 7, "shares": [29, 14, 14, 43]}],
            )

    def test_single_builder_folder_verifies_offline_and_rejects_tampering(self) -> None:
        def row(*values: object) -> dict[str, str]:
            return dict(zip("ABCDEFG"[: len(values)], map(str, values), strict=True))

        synthetic_tabs = {
            "vill-numbers": [row(*schedule.COLUMNS), row(0, 0, 0, 0, 0, 0, 0), row(7, 0, 2, 1, 3, 1, 0)],
            "build-order": [row(*schedule.ORDER_COLUMNS)],
            "positions": [row("1v1", "yes")],
            "civs": [row("franks", "yes")],
            "map-style": [row("style-arabia", "yes")],
            "map-type": [row("Type", "If True", "If False"), row("arabia", "yes", "no")],
            "options": [row("option", "value")],
        }
        with (
            TemporaryDirectory() as tmp,
            patch.object(teacher.audit, "urlopen", side_effect=AssertionError("network forbidden")),
        ):
            base = Path(tmp)
            folder = base / "strategy-builder"
            files: dict[str, str] = {}
            for name in teacher.audit.INPUTS:
                dest = folder / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                content = f"synthetic:{name}".encode()
                dest.write_bytes(content)
                files[name] = sha256(content).hexdigest()
            manifest = json.loads(teacher.audit.MANIFEST.read_text(encoding="utf8"))
            alpha_files = dict(files)
            alpha_files["readme.md"] = sha256(b"synthetic:alpha-readme").hexdigest()
            manifest["builder"]["snapshot"]["files"] = files
            manifest["builder"]["alpha"]["files"] = alpha_files
            manifest_path = _write_json(base / "sources.json", manifest)
            locks = {
                "alpha": ("strategy-builder-1.0", manifest["builder"]["alpha"]["commit"],
                          teacher.audit.summary(alpha_files)),
                "snapshot": ("strategy-builder", manifest["builder"]["snapshot"]["commit"],
                             teacher.audit.summary(files)),
            }
            with (
                patch.object(teacher.audit, "MANIFEST", manifest_path),
                patch.object(teacher.schedule, "LOCKS", locks),
                patch.object(teacher.audit, "values", return_value=synthetic_tabs),
            ):
                got = teacher.examples(folder)
                self.assertEqual(len(got), len(teacher.audit.ORDERS))
                self.assertEqual(
                    got[0],
                    {"source": f"strategy-builder:{sorted(teacher.audit.ORDERS)[0]}",
                     "age": 1, "workers": 7, "shares": [29, 14, 14, 43]},
                )
                # Tampering with readme.md or any workbook fails closed offline.
                (folder / "readme.md").write_bytes(b"tampered")
                with self.assertRaises(ValueError):
                    teacher.examples(folder)

    def test_cross_format_equivalence(self) -> None:
        p1 = schedule.Point(7, 0, 2, 1, 3, 1, 0)
        p2 = schedule.Point(12, 100, 5, 4, 1, 2, 0)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels_path = _write_json(root / "labels.json", {
                "goods": ["food", "wood", "gold", "stone"],
                "source": "public Builder plan anchors",
                "rows": [
                    {"state": {"age": 2, "villagers": 12, "plan": "alpha"}, "counts": [5, 4, 2, 1]},
                    {"state": {"age": 1, "villagers": 7, "plan": "alpha"}, "counts": [2, 1, 1, 3]},
                ],
            })
            sched_path = _write_json(root / "schedule.json", {
                "schema": "local-schedule-v1",
                "books": {"alpha": {"points": [asdict(p1), asdict(p2)]}},
            })
            self.assertEqual(teacher.examples(labels_path), teacher.examples(sched_path))

    def test_rejects_missing_corrupt_ambiguous_and_invalid_inputs(self) -> None:
        for bad_path in ("", "   ", None, 123, ["labels.json"]):
            with self.subTest(bad_path=bad_path), self.assertRaises(ValueError):
                teacher.examples(bad_path)  # type: ignore[arg-type]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                teacher.examples(root / "does-not-exist.json")

            # Empty directory has no supported archive.
            empty = root / "empty"
            empty.mkdir()
            with self.assertRaises(ValueError):
                teacher.examples(empty)

            # Directory with both labels.json and schedule.json is ambiguous.
            ambig = root / "ambig"
            ambig.mkdir()
            _write_json(ambig / "labels.json", {
                "goods": ["food", "wood", "gold", "stone"],
                "rows": [{"state": {"age": 1, "villagers": 1, "plan": "p"}, "counts": [1, 0, 0, 0]}],
            })
            _write_json(ambig / "schedule.json", {
                "schema": "local-schedule-v1",
                "books": {"p": {"points": [_point_dict(1, 0, 1, 0, 0, 0, 0)]}},
            })
            with self.assertRaises(ValueError):
                teacher.examples(ambig)

            bad_json = root / "bad.json"
            bad_json.write_text("{not json", encoding="utf8")
            with self.assertRaises(ValueError):
                teacher.examples(bad_json)

            invalid_payloads: list[tuple[str, object]] = [
                ("wrong-goods-order", {
                    "goods": ["food", "wood", "stone", "gold"],
                    "rows": [{"state": {"age": 1, "villagers": 1, "plan": "p"}, "counts": [1, 0, 0, 0]}],
                }),
                ("bool-age", {
                    "goods": ["food", "wood", "gold", "stone"],
                    "rows": [{"state": {"age": True, "villagers": 1, "plan": "p"}, "counts": [1, 0, 0, 0]}],
                }),
                ("age-out-of-range", {
                    "goods": ["food", "wood", "gold", "stone"],
                    "rows": [{"state": {"age": 5, "villagers": 1, "plan": "p"}, "counts": [1, 0, 0, 0]}],
                }),
                ("count-sum-mismatch", {
                    "goods": ["food", "wood", "gold", "stone"],
                    "rows": [{"state": {"age": 1, "villagers": 5, "plan": "p"}, "counts": [1, 1, 1, 1]}],
                }),
                ("duplicate-label-state", {
                    "goods": ["food", "wood", "gold", "stone"],
                    "rows": [
                        {"state": {"age": 1, "villagers": 2, "plan": "p"}, "counts": [1, 1, 0, 0]},
                        {"state": {"age": 1, "villagers": 2, "plan": "p"}, "counts": [2, 0, 0, 0]},
                    ],
                }),
                ("schedule-only-non-fixed", {
                    "schema": "local-schedule-v1",
                    "books": {"p": {"points": [_point_dict(0, 0, 0, 0, 0, 0, 0), _point_dict(5, 50, 2, 2, 1, 0, 0)]}},
                }),
                ("schedule-duplicate-coord", {
                    "schema": "local-schedule-v1",
                    "books": {"p": {"points": [_point_dict(5, 0, 3, 2, 0, 0, 0), _point_dict(5, 0, 2, 3, 0, 0, 0)]}},
                }),
                ("points-empty", []),
                ("points-non-fixed", [_point_dict(5, 100, 2, 2, 0, 0, 1)]),
                ("points-duplicate", [_point_dict(5, 0, 3, 2, 0, 0, 0), _point_dict(5, 0, 3, 2, 0, 0, 0)]),
                ("unknown-dict", {"schema": "other"}),
            ]
            for name, payload in invalid_payloads:
                path = _write_json(root / f"{name}.json", payload)
                with self.subTest(case=name), self.assertRaises(ValueError):
                    teacher.examples(path)


if __name__ == "__main__":
    unittest.main()

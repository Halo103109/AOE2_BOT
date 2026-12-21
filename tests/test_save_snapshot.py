"""Synthetic save fragments only. Never read a local game profile in the suite."""
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from unittest import TestCase
import zlib

from tools.save_snapshot import main, read_snapshot


def synthetic(seats=2, *, inconsistent=False, bad_clock=False, build=188329,
              time_ms=2430664, particles=3, bad_value=False, with_units=False, names=None):
    header = struct.pack("<8sfII", b"VER 9.4", -1.0, 4515430, build)
    tick = struct.pack("<III31xB", time_ms, time_ms - 13, 13, seats + 1)
    rounded = time_ms // 1000 * 1000 + 1000 * bad_clock
    state = struct.pack("<II", rounded, particles) + bytes(27 * particles + 4)
    data = bytearray(header + tick + state)

    def add_object(kind, player, unit, instance, xy, hp=100, inside=-1):
        data.extend(struct.pack("<BBHHifIIbff", kind, player, unit, 777, inside, hp,
                                2 if hp else 4, instance, 0, *xy))

    for i in range(seats + 1):
        name = b"Gaia" if i == 0 else (names or {}).get(i, b"private-player")
        data += bytes(7 + 5 * (seats + 1)) + struct.pack("<H", len(name) + 1) + name
        data += b"\x00\x16\x59\x02\x00\x00\x21"
        values = [0] * 601
        if i:
            values[37] = 1
            values[0] = 100 * i if not bad_value else float("nan")
            values[6], values[32] = 3, 200
            for j in range(1, seats + 1):
                if i == j:
                    continue
                values[300 + j] = i
                values[325 + j] = j
                values[400 + j] = 80 * i
                values[20] += i
                values[154] += j
            values[154] += 1
            if inconsistent and i == 1:
                values[327] += 1
        data += struct.pack("<601f", *values)
        if with_units and i == 1:
            add_object(80, i, 109, 1001, (10, 10))
            add_object(80, i, 562, 1002, (40, 10))
            add_object(70, i, 123, 1003, (43, 14))
            add_object(70, i, 1258, 1004, (40, 50), 175)
            add_object(70, i, 38, 1005, (50, 52), 0)
        if with_units and i == 2:
            add_object(80, i, 109, 2001, (50, 50))
            add_object(70, i, 259, 2002, (50, 50), 40, 2001)
            add_object(80, i, 84, 2003, (60, 65), 5)
    return zlib.compress(data, wbits=-15)


class SaveSnapshotTests(TestCase):
    def check_save(self, payload, land=False, **kwargs):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.aoe2spgame"
            path.write_bytes(payload)
            return read_snapshot(path, land=land, **kwargs)

    def test_garrison_camps_and_distances_include_zero_hp_separately(self):
        payload = synthetic(with_units=True)
        first, second = self.check_save(payload, land=True)["players"]
        self.assertEqual(second["land"]["villagers_in_tc"], 1)
        self.assertEqual(second["land"]["building_hp"]["market"], [5])
        self.assertEqual(second["land"]["dropoff_distance"], {})
        self.assertEqual(first["land"]["dropoff_distance"]["wood"]["median"], 5)
        self.assertEqual(first["land"]["nearest_tc_by_other_slot"], [
            {"slot": 2, "units": [
                {"unit": "battering_ram", "hp": 175, "distance": 10},
                {"unit": "knight_line", "hp": 0, "distance": 2},
            ]}])
        self.assertNotIn("land", self.check_save(payload)["players"][0])
        with self.assertRaisesRegex(ValueError, "Villager count"):
            self.check_save(synthetic(), land=True)

    def test_numeric_snapshots_with_different_player_counts(self):
        for seats in (2, 3, 5, 8):
            with self.subTest(seats=seats):
                result = self.check_save(synthetic(seats))
                self.assertEqual(result["world_ms"], 2430664)
                self.assertEqual(result["kind"], "checkpoint")
                self.assertNotIn("private", json.dumps(result))
                self.assertEqual(len(result["players"]), seats)
                first = result["players"][0]
                self.assertEqual(first["kills_vs_players"], seats - 1)
                self.assertEqual(first["lost_to_players"], sum(range(2, seats + 1)))
                self.assertEqual(first["killed_by_others"], first["lost_to_players"] + 1)
                self.assertEqual(first["unit_kill_value"], 80 * (seats - 1))

    def test_variable_particle_count_and_high_word_boundary(self):
        # 2,621,440 ms changes the high word inside second 2621.
        for count in (0, 30):
            result = self.check_save(synthetic(time_ms=2621441, particles=count))
            self.assertEqual(result["world_ms"], 2621441)

    def test_no_report_for_malformed_or_mismatched_data(self):
        for payload in (b"invalid", synthetic()[:-1], synthetic() + b"junk",
                        synthetic(build=188328), synthetic(bad_clock=True),
                        synthetic(inconsistent=True), synthetic(bad_value=True)):
            with self.assertRaises(ValueError):
                self.check_save(payload)

    def test_slot_label_is_exact_and_never_exported(self):
        label = "示例-AI 1.0"
        payload = synthetic(3, names={2: label.encode(), 3: b"private-player 1.0"})
        result = self.check_save(payload, expected_ai=(2, label))
        self.assertEqual(result, self.check_save(payload))
        for expected in [(1, label), (2, "AI 1.0"), (2, "示例-AI"), (2, ""),
                         (2, label + "\0"), (3, label), (4, label), (0, label), (True, label)]:
            with self.subTest(expected=expected), self.assertRaises(ValueError) as caught:
                self.check_save(payload, expected_ai=expected)
            self.assertNotIn("private", str(caught.exception))
            self.assertNotIn(label, str(caught.exception))

    def test_batch_mismatch_does_not_archive_partial_results(self):
        from unittest.mock import patch

        with TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{i}.aoe2spgame" for i in (1, 2)]
            for i, path in enumerate(paths, 1):
                path.write_bytes(synthetic(names={i: b"Example 2"}))
            with patch("tools.save_snapshot.project_data.save_json") as save:
                with self.assertRaisesRegex(ValueError, "does not match slot 1"):
                    main(["--expect-ai", "1", "Example 2", *map(str, paths)])
                save.assert_not_called()

    def test_recording_rejected_before_opening_file(self):
        with self.assertRaisesRegex(ValueError, "single-player"):
            read_snapshot("not-a-save.aoe2record")

"""Synthetic shots stay in memory. No native scores, game access or balance assumptions."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Rules
from tools import sim_shot_calibration as sh


def token(label):
    return sha256(label.encode()).hexdigest()


def synthetic(source, split="pilot"):
    rows = sh.plan(split, source, synthetic=True)
    for row in rows:
        stopped = row["pause_for_ms"] != "0"
        row.update(status="ok", runner=token(row["source"]), fixture=token(row["source"]+row["run"]),
                   range_mt=str(round(float(row["offset_y"])*1000)), crossing_error_mt="0",
                   speed_mt_s="1400" if row["moving"] == "1" else "0",
                   ack_ms="?", shooter_move_ms="-", release_ms="100", hit_ms="400",
                   repeat_ms="350" if row["shooters"] == "1" else "-", fire_count="3",
                   stop_ms="300" if stopped else "-",
                   resume_ms=str(300+int(row["pause_for_ms"])) if stopped else "-",
                   hp0="100", hp_end="85", first_loss_hp="5", sink_ms="-",
                   unload_ms="15000" if row["riders"] != "0" else "-", unloaded=row["riders"])
    return rows


def cli(*args):
    with redirect_stdout(StringIO()) as capture:
        sh.main([str(a) for a in args])
    return json.loads(capture.getvalue())


class ShotCalibrationTests(unittest.TestCase):
    def test_sealed_plans_and_independent_families(self):
        families, layouts = set(), set()
        for split, n in zip(sh.SPLITS, (14, 14, 28), strict=True):
            tables = {key: sh.plan(split, key) for key in sh.SOURCES}
            for key, rows in tables.items():
                path = sh.PROTOCOL.parent/f"{split}-{key}.csv"
                self.assertEqual(sh.read(path), rows)
                self.assertEqual(len(rows), n)
                self.assertEqual(sh.check(rows, split, key)["pending"], n)
                self.assertTrue(all(not any(row[k] for k in sh.OBS) for row in rows))
            self.assertEqual([dict(x, source="native") for x in tables["sim"]], tables["native"])
            result = sh.compare(tables["sim"], tables["native"], split)
            self.assertEqual(result["verdict"], "incomplete")
            self.assertNotIn("cells", result)
            for i in range(0, n, 14):
                block = tables["sim"][i:i+14]
                self.assertEqual(sum(int(x["limit_ms"]) for x in block), 120000)
                self.assertNotIn(block[0]["family"], families)
                families.add(block[0]["family"])
                signature = (block[0]["gate_x"], block[0]["offset_y"], block[1]["offset_y"])
                self.assertNotIn(signature, layouts)
                layouts.add(signature)
                for left, right in zip(block[:7], reversed(block[7:]), strict=True):
                    for k in ("seed", "condition", "family", "pause_for_ms", "lane_y", "offset_y"):
                        self.assertEqual(left[k], right[k])
                    east, west = sh.layout(left), sh.layout(right)
                    for k in ("gate", "goal"):
                        self.assertEqual(east[k][0]+west[k][0], 48)
                        self.assertEqual(east[k][1], west[k][1])
                    self.assertEqual(left["shooter_slot"], right["transport_slot"])
                    self.assertEqual(left["transport_slot"], right["shooter_slot"])
                    self.assertEqual((east["heading"], west["heading"]), (1, -1))

    def test_shooting_does_not_require_moving_first(self):
        row = synthetic("sim")[0]
        self.assertEqual(sh.measurement(row)["times"]["shooter_move_ms"], "-")
        row.update(ack_ms="0", release_ms="100", hit_ms="1000", shooter_move_ms="1700")
        self.assertEqual(sh.measurement(row)["times"]["first_loss_lag_ms"], (900, 900))
        self.assertRaises(ValueError, sh.measurement, dict(row, ack_ms="200"))

    def test_experience_is_never_created_by_the_fixture_path(self):
        for split in sh.SPLITS:
            a, b = (synthetic(k, split) for k in sh.SOURCES)
            result = sh.compare(a, b, split, synthetic=True)
            self.assertEqual(result["verdict"], "synthetic_only")
            self.assertFalse(result["training_eligible"])
            self.assertEqual(len(result["cells"]), len(a)//2)
            self.assertRaises(ValueError, sh.compare, a, b, split)
            self.assertRaises(ValueError, sh.check, [dict(r, source="native") for r in b], split, "native")
            self.assertRaises(ValueError, sh.check, b, split, "native", synthetic=True, folder=Path("."))
            b[1]["fixture"] = a[0]["fixture"]
            self.assertRaises(ValueError, sh.compare, a, b, split, synthetic=True)

    def test_intervals_missing_release_and_no_hit_have_different_meanings(self):
        a, b = (synthetic(k) for k in sh.SOURCES)
        b[0].update(release_ms="300..400", repeat_ms="550..650", hit_ms="850..870")
        b[1].update(release_ms="?", repeat_ms="?", first_loss_hp="?", fire_count="?")
        b[2].update(hit_ms="-", first_loss_hp="-", hp_end="100")
        b[3].update(release_ms="-", repeat_ms="-", fire_count="0", hit_ms="-",
                    first_loss_hp="-", hp_end="100")
        result = sh.compare(a, b, synthetic=True)
        cells = result["cells"]
        near = cells["Q01/shot/static_near"]["east"]
        self.assertEqual(near["timing"]["release_ms"]["sim_minus_native_ms"], [-300, -200])
        self.assertEqual(near["timing"]["release_ms"]["abs_ms"], [200, 300])
        self.assertIn("release_ms", near["uncertain"])
        self.assertIn("hit_ms", near["flags"])
        self.assertEqual(near["native"]["times"]["first_loss_lag_ms"], (450, 570))
        self.assertIn("cycle_ms", cells["Q01/shot/static_far"]["uncertain"])
        self.assertEqual(cells["Q01/shot/cross_near"]["east"]["timing"]["hit_ms"]["state"],
                         "event_mismatch")
        self.assertNotIn("no_fire", cells["Q01/shot/cross_near"]["flags"])
        self.assertIn("no_fire", cells["Q01/shot/cross_far"]["flags"])
        self.assertEqual(result["loss_contrasts_bp"]["Q01"]["cross_near-static_near"]["east"]
                         ["absolute_error_bp"], 1500)
        self.assertRaises(ValueError, sh.measurement, b[0], 200)

    def test_mirror_signs_do_not_cancel_and_lost_riders_are_counted_once(self):
        a, b = (synthetic(k) for k in sh.SOURCES)
        a[0]["hp_end"] = "68"
        b[-1]["hp_end"] = "68"
        b[6].update(sink_ms="3000", hp_end="0", resume_ms="-", unloaded="0", unload_ms="-")
        b[5].update(sink_ms="17000", hp_end="0", unloaded="2")
        cells = sh.compare(a, b, synthetic=True)["cells"]
        cell = cells["Q01/shot/static_near"]
        self.assertEqual([cell[k]["sim_minus_native"]["loss_bp"] for k in ("east", "west")], [1700, -1700])
        self.assertIn("loss_bp", cell["flags"])
        self.assertIn("sink_ms", cells["Q01/landing/rally"]["flags"])
        self.assertEqual(cells["Q01/landing/rally"]["east"]["native"]["lost_aboard"], 4)
        direct = cells["Q01/landing/direct"]["east"]["native"]
        self.assertEqual((direct["landed"], direct["lost_aboard"], direct["still_aboard"]), (2, 2, 0))

    def test_incomplete_rejected_and_tripwire_rows(self):
        a, b = (synthetic(k) for k in sh.SOURCES)
        a[0] = sh.plan(synthetic=True)[0]
        report = sh.compare(a, b, synthetic=True)
        self.assertEqual(report["sim"]["pending"], 1)
        self.assertNotIn("cells", report)
        a[0].update(status="unsupported", runner=a[1]["runner"], fixture=token("failed"))
        self.assertEqual(sh.compare(a, b, synthetic=True)["verdict"], "trial_failure")
        a[0]["hp0"] = "100"
        self.assertRaises(ValueError, sh.check, a, synthetic=True)
        for wrong in (a[:-1], b[::-1], b+b[:1], [dict(b[0], direction="west")]+b[1:]):
            self.assertRaises(ValueError, sh.check, wrong, "pilot", "native", synthetic=True)

    def test_reject_impossible_observations(self):
        sample = synthetic("sim")
        for column in sh.DETAIL:
            with self.subTest(missing=column):
                self.assertRaises(ValueError, sh.measurement, dict(sample[0], **{column: ""}))
        for index, tweaks in [(0, dict(ack_ms="-")), (0, dict(release_ms="550..10")),
                              (0, dict(hit_ms="4001")), (0, dict(hit_ms="?")),
                              (0, dict(hit_ms="50", release_ms="51..80")),
                              (0, dict(fire_count="1")), (0, dict(first_loss_hp="16")),
                              (0, dict(speed_mt_s="1")), (0, dict(range_mt="1e3")),
                              (0, dict(hp0="0")), (1, dict(hp_end="101")),
                              (1, dict(hp_end="0")), (2, dict(speed_mt_s="0")),
                              (2, dict(ack_ms="101")), (3, dict(stop_ms="300")),
                              (4, dict(resume_ms="100")), (4, dict(stop_ms="-")),
                              (5, dict(unloaded="5")), (5, dict(unloaded="0")),
                              (5, dict(repeat_ms="200")), (5, dict(hp_end="0", sink_ms="7000")),
                              (6, dict(resume_ms="-")), (6, dict(sink_ms="8000"))]:
            with self.subTest(row=index, tweaks=tweaks):
                self.assertRaises(ValueError, sh.measurement, dict(sample[index], **tweaks))

    def test_source_integrity_and_missing_evidence(self):
        rows = synthetic("sim")
        for change in (dict(seed="5"), dict(run="100"), dict(protocol=token("changed")),
                       dict(runner=token("another")), dict(fixture=rows[1]["fixture"]),
                       dict(sim_trace=token("mixed")), dict(status="pending"), dict(rogue="")):
            with self.subTest(change=change):
                self.assertRaises(ValueError, sh.check, [dict(rows[0], **change)]+rows[1:], synthetic=True)
        # Metadata alone cannot produce a comparison, even if every field was copied.
        a, b = synthetic("sim"), synthetic("native")
        for rows, src, proof in ((a, "sim", "sim_trace"), (b, "native", "native_capture")):
            for row in rows:
                row[proof] = row["fixture"]
                row.update(source=src, fixture="")
        self.assertEqual(sh.compare(a, b)["verdict"], "unverified")
        self.assertNotIn("cells", sh.compare(a, b))

    def test_bind_and_verify_failed_capture_without_synthetic_native_scores(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            draft = d/"draft.csv"
            original = sh.plan(source="native")
            original[0].update(status="unobserved")
            sh.create(draft, original)
            cfg = json.loads((sh.PROTOCOL.parent/"native-runner.example.json").read_bytes())
            metadata = d/"runner.json"
            metadata.write_text(json.dumps(cfg), encoding="utf8")
            self.assertRaises(ValueError, sh.bind_native, original, d)
            cfg.update(origin="local-game-observation", method="test of failure path only", resolution_ms=20)
            metadata.write_text(json.dumps(cfg), encoding="utf8")
            self.assertRaises(ValueError, sh.bind_native, original, d)
            capture = d/"001.capture"
            capture.write_text('{"origin":"shot-v2-sim"}', encoding="utf8")
            self.assertRaises(ValueError, sh.bind_native, original, d)
            capture.write_text("synthetic failure only", encoding="utf8")
            report = cli("bind", draft)
            self.assertTrue(report["evidence_checked"])
            self.assertEqual((report["pending"], report["rows_ok"]), (13, 0))
            target = d/"observations.csv"
            self.assertEqual(cli("check", target, "--source", "native", "--verify"), report)
            self.assertRaises(FileExistsError, cli, "bind", draft)
            altered = sh.read(target)
            altered[0]["status"] = "interrupted"
            self.assertRaises(ValueError, sh.check, altered, "pilot", "native", folder=d)
            capture.write_text("changed", encoding="utf8")
            self.assertRaises(ValueError, cli, "check", target, "--source", "native", "--verify")

    def test_simulation_real_orders_and_no_fixture_writes(self):
        rules = Rules.load()
        rows = sh.plan()
        self.assertRaises(ValueError, sh.simulate_one, sh.plan(source="native")[0], rules, 4)
        self.assertRaises(ValueError, sh.simulate_one, rows[0], rules, 7)
        self.assertRaises(ValueError, sh.simulate_one, dict(rows[0], gate_x="8.5"), rules, 4)
        for hz in (4, 8):
            d, trace = sh.simulate_one(rows[5], rules, hz)
            self.assertEqual(d["source"], "sim")
            self.assertEqual(d["shooter_move_ms"], "-")
            self.assertEqual(trace["origin"], "shot-v2-sim")
            events = trace["events"]
            self.assertEqual(sum(e["event"] == "boarded" for e in events), 4)
            self.assertEqual(sum(e["event"] == "unloaded" for e in events), int(d["unloaded"]))
            self.assertEqual(sum(e["event"] == "fire" for e in events), int(d["fire_count"]))
            self.assertGreater(int(d["fire_count"]), 0)
            self.assertEqual(d["ack_ms"], "0")
            self.assertEqual(d["release_ms"], str(round(1000/hz)))
            self.assertEqual(d["hp0"], str(rules.types["transport"].hp))
            self.assertEqual(set(d[k] for k in sh.PROOFS), {""})
            self.assertEqual((d, trace), sh.simulate_one(rows[5], rules, hz))

    def test_simulation_bundle_cli_vs_empty_native(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root/"native.csv"
            self.assertEqual(cli("plan", raw, "--source", "native")["rows_ok"], 0)
            self.assertRaises(FileExistsError, cli, "plan", raw, "--source", "native")
            a, b = root/"first", root/"repeated"
            first = cli("simulate", a)
            self.assertEqual(first["rows_ok"], 14)
            self.assertTrue(first["evidence_checked"])
            archive = json.loads((sh.PROTOCOL.parent/"sim-pilot-receipts.json").read_bytes())
            self.assertEqual(archive["protocol"], sh.STAMP)
            self.assertFalse(archive["training_eligible"])
            self.assertEqual(archive["source"], "sim")
            self.assertEqual({(r["profile"], r["hz"]) for r in archive["runs"]},
                             {(tag, hz) for tag in ("reference", "imperial") for hz in (4, 8, 16, 32)})
            cfg = json.loads((a/"runner.json").read_bytes())
            if cfg["core"] == archive["kernel_sha256"] and cfg["driver"] == archive["driver"]:
                baseline = archive["runs"][0]
                self.assertEqual(first["runner"], baseline["runner_sha256"])
                self.assertEqual(json.loads((a/"receipt.json").read_bytes())["sheet_sha256"],
                                 baseline["sheet_sha256"])
            self.assertEqual(first, cli("simulate", b))
            self.assertEqual((a/"observations.csv").read_bytes(), (b/"observations.csv").read_bytes())
            self.assertRaises(FileExistsError, cli, "simulate", a)
            self.assertEqual(cli("compare", a/"observations.csv", raw)["verdict"], "incomplete")
            (a/"005.trace.json").write_text("tampered", encoding="utf8")
            self.assertRaises(ValueError, cli, "compare", a/"observations.csv", raw)
            raw.write_text("wrong,header\n", encoding="utf8")
            self.assertRaises(ValueError, sh.read, raw)


if __name__ == "__main__":
    unittest.main()

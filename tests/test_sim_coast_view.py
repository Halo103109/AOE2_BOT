from __future__ import annotations

import base64
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

from sim import Rules, viewer
from tools.sim_coast_chain import ChainConfig, run_chain
from tools.sim_coast_view import _merge_markers, build_markers, capture_chain, export_chain, main


def _decode_record(page: str) -> dict:
    match = re.search(r'<script type="application/json" id="record">(.*?)</script>', page, re.S)
    assert match is not None
    return json.loads(match[1])


class CoastViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()
        cls.baseline_cfg = ChainConfig("baseline", seed=41, reverse=False)
        cls.baseline_ref = run_chain(cls.baseline_cfg, rules=cls.rules)
        cls.baseline_rec, cls.baseline_sum = capture_chain(cls.baseline_cfg, rules=cls.rules, every=2)

    def test_blockade_notes_exclude_local_congestion(self):
        summary = dict(self.baseline_sum)
        summary["blockade"] = dict(summary["blockade"], sealed_unlaunched_ships=2,
                                   completed_unlaunched_ships=7, sealed_stalled_s=15,
                                   other_stalled_s=4, stalled_completed_s=19)
        summary["release"] = dict(summary["release"], sealed_stalled_released=2, stalled_ships_released=7)
        ticks = dict(seal=4, stall=5, unblock=6, stalled_release=7, sealed_release=9)
        notes = {m["tick"]: m["note"] for m in build_markers(summary, ticks)}
        self.assertEqual(list(notes), [4, 5, 9])
        self.assertIn("堵住 2 艘", notes[4])
        self.assertIn("封锁耽搁 15 秒", notes[5])
        self.assertIn("其他原因耽搁 4 秒", notes[5])
        self.assertIn("放行 2 艘", notes[9])

    def test_baseline_matches_run_chain_and_marks_all_five_stages(self):
        rec = self.baseline_rec
        summary = self.baseline_sum
        self.assertEqual(summary, self.baseline_ref)
        self.assertEqual(rec["schema"], "sim.viewer.v1")
        self.assertEqual(rec["mode"], "scenario")
        self.assertEqual(rec["rules"], self.rules.fingerprint)
        self.assertEqual(rec["hz"], 4)
        self.assertEqual(rec["interval"], 1.0)
        self.assertEqual(rec["every"], 2)
        self.assertEqual(rec["stop"], "timeout")

        markers = rec["markers"]
        expected = [
            (round(summary["stages"]["shore_lure"]["start_s"] * 4), "岸堡诱船开火"),
            (round(summary["stages"]["channel_contest"]["start_s"] * 4), "舰队抢占航道"),
            (round(summary["stages"]["port_blockade"]["start_s"] * 4), "泊位占满封港"),
            (round(summary["blockade"]["first_stall_s"] * 4), "完工排队阻塞"),
            (round(summary["stages"]["release_or_switch"]["start_s"] * 4), "主港解封放行"),
            (round(summary["stages"]["shore_bombard"]["start_s"] * 4), "炮舰岸轰命中"),
        ]
        self.assertEqual([(m["tick"], m["label"]) for m in markers], expected)
        self.assertEqual([m["tick"] for m in markers], sorted({m["tick"] for m in markers}))

        # Regular frames carry all recorded views; intermediate event ticks carry only ref.
        by_tick = {f["tick"]: f for f in rec["frames"]}
        self.assertEqual(set(by_tick[0]["views"]), {"ref", "2", "7"})
        self.assertEqual(set(by_tick[1000]["views"]), {"ref", "2", "7"})
        extra_ticks = {tick for tick, frame in by_tick.items() if set(frame["views"]) == {"ref"}}
        self.assertEqual(extra_ticks, {m["tick"] for m in markers if m["tick"] % 8 != 0 and m["tick"] != 1000})
        self.assertTrue(extra_ticks)

        # Berth occupancy, dock queue stall & final casualty stats are visible in viewer frames.
        seal_tick = round(summary["stages"]["port_blockade"]["start_s"] * 4)
        seal_ref = by_tick[seal_tick]["views"]["ref"]
        occupied_berths = {
            (int(u["pos"][0]), int(u["pos"][1]))
            for u in seal_ref["units"]
            if u["owner"] == "7" and u["kind"] == "galley"
        }
        self.assertTrue({(50, 17), (51, 17)} <= occupied_berths)

        stall_tick = round(summary["blockade"]["first_stall_s"] * 4)
        stall_ref = by_tick[stall_tick]["views"]["ref"]
        att_docks = [u for u in stall_ref["units"] if u["owner"] == "2" and u["kind"] == "dock"]
        self.assertEqual(len(att_docks), 1)
        self.assertTrue(att_docks[0]["queue"])

        end_stats = {p["owner"]: p for p in by_tick[1000]["views"]["ref"]["stats"]}
        self.assertEqual(end_stats["2"]["fallen"], summary["channel"]["attacker_warship_losses_total"])
        self.assertEqual(end_stats["7"]["fallen"], summary["channel"]["defender_warship_losses_total"])
        self.assertGreaterEqual(
            sum(v for k, v in end_stats["2"]["lost"].items() if k in ("tower", "house")),
            summary["bombard"]["structures_destroyed"],
        )

        # Offline self-contained HTML with CSP script hash and vector SVG only.
        page = viewer.render(rec)
        script = re.search(r"<script>(.*?)</script>", page, re.S)[1]
        expected_hash = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
        self.assertIn("script-src 'sha256-" + expected_hash + "'", page)
        self.assertIn("connect-src 'none'", page)
        self.assertIn('<svg id="map"', page)
        self.assertNotIn("innerHTML", script)
        self.assertNotRegex(page, r"<(?:img|script|link)\s+[^>]*(?:href|src)=")
        decoded = _decode_record(page)
        self.assertEqual(decoded["markers"], markers)
        self.assertEqual(len(decoded["frames"]), len(rec["frames"]))

    def test_port_switch_and_counterfactuals_only_mark_triggered_stages(self):
        ps_cfg = ChainConfig("port_switch", seed=41)
        ps_rec, ps_sum = capture_chain(ps_cfg, rules=self.rules, every=4)
        self.assertEqual(ps_sum, run_chain(ps_cfg, rules=self.rules))
        ps_labels = [m["label"] for m in ps_rec["markers"]]
        for expected_label in (
            "岸堡诱船开火",
            "舰队抢占航道",
            "泊位占满封港",
            "完工排队阻塞",
            "换口建备用坞",
            "备用港首舰出港",
            "主港解封放行",
            "炮舰岸轰命中",
        ):
            self.assertIn(expected_label, ps_labels)
        built_tick = round(ps_sum["release"]["alt_dock_built_s"] * 4)
        built_frame = next(f for f in ps_rec["frames"] if f["tick"] == built_tick)
        att_docks = [
            u for u in built_frame["views"]["ref"]["units"]
            if u["owner"] == "2" and u["kind"] == "dock" and u["finished"]
        ]
        self.assertEqual(len(att_docks), 2)

        # Counterfactuals omit untriggered stage markers strictly.
        cases = [
            (ChainConfig("no_fort", seed=41, limit_s=100.0), {"舰队抢占航道"}, {"岸堡诱船开火"}),
            (
                ChainConfig("no_blockade", seed=41, limit_s=120.0),
                {"岸堡诱船开火", "舰队抢占航道"},
                {"泊位占满封港", "完工排队阻塞", "主港解封放行", "换口建备用坞"},
            ),
            (
                ChainConfig("no_bombard", seed=41, limit_s=250.0),
                {"岸堡诱船开火", "舰队抢占航道", "泊位占满封港", "完工排队阻塞", "主港解封放行"},
                {"炮舰岸轰命中"},
            ),
            (
                ChainConfig("no_alt_cove", seed=41, limit_s=250.0),
                {"岸堡诱船开火", "舰队抢占航道", "泊位占满封港", "完工排队阻塞", "炮舰岸轰命中"},
                {"换口建备用坞", "备用港首舰出港", "主港解封放行"},
            ),
        ]
        for cfg, must_have, must_omit in cases:
            with self.subTest(variant=cfg.variant):
                rec, summary = capture_chain(cfg, rules=self.rules, every=5)
                self.assertEqual(summary, run_chain(cfg, rules=self.rules))
                labels = {m["label"] for m in rec.get("markers", [])}
                self.assertTrue(must_have <= labels, f"{cfg.variant}: missing {must_have - labels}")
                self.assertFalse(must_omit & labels, f"{cfg.variant}: unexpected {must_omit & labels}")
                viewer.render(rec)

    def test_mirror_parity_and_terrain_reflection(self):
        rev_cfg = ChainConfig("baseline", seed=41, reverse=True)
        rev_rec, rev_sum = capture_chain(rev_cfg, rules=self.rules, every=2)
        self.assertEqual(rev_sum, run_chain(rev_cfg, rules=self.rules))
        self.assertEqual(rev_rec["terrain"], [row[::-1] for row in self.baseline_rec["terrain"]])
        self.assertEqual(
            [(m["tick"], m["label"]) for m in rev_rec["markers"]],
            [(m["tick"], m["label"]) for m in self.baseline_rec["markers"]],
        )
        viewer.render(rev_rec)

        # Multi-seed mirror check on short horizon.
        for seed in (29, 53):
            with self.subTest(seed=seed):
                c_l = ChainConfig("baseline", seed=seed, reverse=False, limit_s=30.0)
                c_r = ChainConfig("baseline", seed=seed, reverse=True, limit_s=30.0)
                r_l, s_l = capture_chain(c_l, rules=self.rules, every=2)
                r_r, s_r = capture_chain(c_r, rules=self.rules, every=2)
                self.assertEqual(s_l, run_chain(c_l, rules=self.rules))
                self.assertEqual(s_r, run_chain(c_r, rules=self.rules))
                self.assertEqual(
                    [(m["tick"], m["label"]) for m in r_l.get("markers", [])],
                    [(m["tick"], m["label"]) for m in r_r.get("markers", [])],
                )

    def test_early_truncation_no_events_and_untriggered_seal(self):
        # 2s horizon: no stage triggers at all -> no markers and no extra frames.
        none_cfg = ChainConfig("baseline", seed=41, limit_s=2.0)
        none_rec, none_sum = capture_chain(none_cfg, rules=self.rules, every=1)
        self.assertEqual(none_sum, run_chain(none_cfg, rules=self.rules))
        self.assertEqual(none_sum["triggered_count"], 0)
        self.assertNotIn("markers", none_rec)
        self.assertEqual([f["tick"] for f in none_rec["frames"]], [0, 4, 8])
        self.assertTrue(all(set(f["views"]) == {"ref", "2", "7"} for f in none_rec["frames"]))
        decoded = _decode_record(viewer.render(none_rec))
        self.assertNotIn("markers", decoded)

        # 30s horizon: only Stage 1 triggered.
        s1_cfg = ChainConfig("baseline", seed=41, limit_s=30.0)
        s1_rec, s1_sum = capture_chain(s1_cfg, rules=self.rules, every=2)
        self.assertEqual(s1_sum, run_chain(s1_cfg, rules=self.rules))
        self.assertEqual([(m["tick"], m["label"]) for m in s1_rec["markers"]], [(19, "岸堡诱船开火")])

        # 75s horizon: harbor seal begins at 58.5s (tick 234), but stall has not happened ->
        # port_blockade is untriggered, so tick 234 must neither be marked nor left as an orphan frame.
        mid_cfg = ChainConfig("baseline", seed=41, limit_s=75.0)
        mid_rec, mid_sum = capture_chain(mid_cfg, rules=self.rules, every=2)
        self.assertEqual(mid_sum, run_chain(mid_cfg, rules=self.rules))
        self.assertFalse(mid_sum["stages"]["port_blockade"]["triggered"])
        self.assertGreater(mid_sum["blockade"]["blockade_sealed_s"], 0.0)
        self.assertEqual([m["label"] for m in mid_rec["markers"]], ["岸堡诱船开火", "舰队抢占航道"])
        self.assertNotIn(234, {f["tick"] for f in mid_rec["frames"]})
        viewer.render(mid_rec)

    def test_single_seat_isolation_and_stats_option(self):
        cfg = ChainConfig("baseline", seed=41, limit_s=30.0)
        ref_sum = run_chain(cfg, rules=self.rules)
        for seat in (2, 7):
            with self.subTest(seat=seat):
                rec, summary = capture_chain(cfg, rules=self.rules, every=2, seat=seat, stats=True)
                self.assertEqual(summary, ref_sum)
                self.assertNotIn("markers", rec)
                self.assertNotIn("winners", rec)
                self.assertEqual(rec["stop"], "sample")
                self.assertEqual(rec["startPage"], "stats")
                self.assertTrue(all(set(f["views"]) == {str(seat)} for f in rec["frames"]))
                self.assertNotIn(19, {f["tick"] for f in rec["frames"]})
                decoded = _decode_record(viewer.render(rec))
                self.assertNotIn("markers", decoded)

    def test_same_tick_marker_merge_respects_viewer_limits(self):
        merged = _merge_markers([
            (40, "事件甲" * 5, "说明甲" * 20),
            (12, "较早事件", "较早说明"),
            (40, "事件乙" * 5, "说明乙" * 20),
        ])
        self.assertEqual([m["tick"] for m in merged], [12, 40])
        for entry in merged:
            self.assertLessEqual(len(entry["label"]), 24)
            self.assertLessEqual(len(entry["note"]), 96)
            self.assertEqual(entry["label"], entry["label"].strip())
            self.assertEqual(entry["note"], entry["note"].strip())

    def test_exclusive_creation_cli_and_validation(self):
        with TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "coast-sample.html"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([
                    "--variant", "baseline",
                    "--seed", "41",
                    "--limit-s", "30",
                    "--every", "2",
                    "--output", str(out_path),
                ])
            self.assertEqual(rc, 0)
            meta = json.loads(buf.getvalue())
            ref_sum = run_chain(ChainConfig("baseline", seed=41, limit_s=30.0), rules=self.rules)
            self.assertEqual(meta["initial_checksum"], ref_sum["initial_checksum"])
            self.assertEqual(meta["final_checksum"], ref_sum["final_checksum"])
            self.assertEqual(meta["trace_sha256"], ref_sum["trace_sha256"])
            self.assertEqual(meta["triggered_count"], 1)
            self.assertEqual(meta["markers"], 1)
            self.assertTrue(meta["accounting_ok"])
            self.assertEqual(meta["rejected_orders"], 0)
            original_bytes = out_path.read_bytes()
            self.assertEqual(meta["sha256"], hashlib.sha256(original_bytes).hexdigest())

            # Exclusive creation: must refuse to overwrite an existing page.
            with self.assertRaises(FileExistsError):
                export_chain(ChainConfig("baseline", seed=41, limit_s=2.0), out_path, rules=self.rules)
            self.assertEqual(out_path.read_bytes(), original_bytes)

            err_buf = io.StringIO()
            with redirect_stderr(err_buf), self.assertRaises(SystemExit) as ctx:
                main(["--limit-s", "2", "--output", str(out_path)])
            self.assertNotEqual(ctx.exception.code, 0)
            self.assertEqual(out_path.read_bytes(), original_bytes)

            # Reject non-.html suffix and invalid options.
            with self.assertRaises(ValueError):
                export_chain(ChainConfig("baseline", seed=41, limit_s=2.0), Path(tmp) / "bad.txt", rules=self.rules)
            with self.assertRaises(ValueError):
                capture_chain(ChainConfig("baseline", seed=41, limit_s=2.0), rules=self.rules, every=0)
            with self.assertRaises(ValueError):
                capture_chain(ChainConfig("baseline", seed=41, limit_s=2.0), rules=self.rules, every=True)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                capture_chain(ChainConfig("baseline", seed=41, limit_s=2.0), rules=self.rules, seat=99)


if __name__ == "__main__":
    unittest.main()

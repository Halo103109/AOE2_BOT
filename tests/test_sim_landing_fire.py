"""Offline regression and attribution tests for tools/sim_landing_fire.py."""
from __future__ import annotations

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import redirect_stdout, redirect_stderr

from sim import Order, Rules
from tools import sim_landing_fire as slf


class TestConfigAndIsolation(unittest.TestCase):
    def test_small_map_and_config_bounds(self):
        with self.assertRaises(ValueError):
            slf.TrialConfig(width=50, height=30)
        with self.assertRaises(ValueError):
            slf.TrialConfig(width=48, height=36)  # 1728 > MAX_CELLS (1600)
        with self.assertRaises(ValueError):
            slf.TrialConfig(width=32, height=30)
        with self.assertRaises(ValueError):
            slf.TrialConfig(water_y=10)
        with self.assertRaises(ValueError):
            slf.TrialConfig(offense_seats=(2, 7), defense_seats=(7,))
        with self.assertRaises(ValueError):
            slf.TrialConfig(offense_seats=(2, 2), defense_seats=(7,))
        with self.assertRaises(ValueError):
            slf.TrialConfig(case="invalid_case")
        with self.assertRaises(ValueError):
            slf.TrialConfig(reverse=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            slf.TrialConfig(hz=4, interval_s=0.3)
        with self.assertRaises(ValueError):
            slf.TrialConfig(decoy_kinds=("scout",) * 5)
        with self.assertRaises(ValueError):
            slf.build_world(slf.TrialConfig(decoy_kinds=("galley",)))
        with self.assertRaises(ValueError):
            slf.build_world(slf.TrialConfig(naval_kinds=("knight",)))

    def test_filter_orders_enforces_strict_public_view(self):
        cfg = slf.TrialConfig(case="lure_cover", seed=17)
        w, _, meta = slf.build_world(cfg)
        view = w.observe(cfg.defense_seats[0])
        own_unit = next(u for u in view.own if not u.inside)

        # Reject attacking a hidden enemy unit not present in view.visible.
        hidden_enemy = meta["naval_ids"][0]
        with self.assertRaises(ValueError):
            slf._filter_orders(lambda _: (Order(own_unit.id, "attack", hidden_enemy),), view)

        # Reject issuing an order for a unit not owned by this seat.
        with self.assertRaises(ValueError):
            slf._filter_orders(lambda _: (Order(meta["transport_id"], "idle"),), view)

        # Reject duplicate orders for the same actor in one tick.
        with self.assertRaises(ValueError):
            slf._filter_orders(
                lambda _: (Order(own_unit.id, "guard"), Order(own_unit.id, "idle")),
                view,
            )


class TestAmphibiousChainAndAttribution(unittest.TestCase):
    def test_continuous_chain_frozen_prefix_and_determinism(self):
        cfg = slf.TrialConfig(case="lure_cover", seed=29)
        first = slf.run_branches(cfg, arms=("hold", "stop_mid", "chase_shore"))
        second = slf.run_branches(cfg, arms=("hold", "stop_mid", "chase_shore"))

        self.assertEqual([r["initial_checksum"] for r in first], [first[0]["initial_checksum"]] * 3)
        self.assertEqual([r["final_checksum"] for r in first], [r["final_checksum"] for r in second])
        self.assertEqual([r["trace_sha256"] for r in first], [r["trace_sha256"] for r in second])

        for row in first:
            amph = row["metrics"]["amphibious"]
            self.assertTrue(amph["landing_succeeded"])
            self.assertFalse(amph["landing_failed"])
            self.assertEqual(amph["failure_reason"], "none")
            self.assertEqual(amph["boarded"], 2)
            self.assertEqual(amph["unloaded"], 2)
            self.assertEqual(amph["drowned"], 0)
            self.assertEqual(amph["still_aboard"], 0)
            self.assertIsNotNone(amph["first_board_s"])
            self.assertIsNotNone(amph["first_unload_s"])
            self.assertGreater(amph["transit_s"], 0.0)
            self.assertGreater(row["metrics"]["receipts"]["prefix_accepted"], 0)
            self.assertEqual(row["metrics"]["receipts"]["prefix_rejected"], 0)
            self.assertEqual(row["metrics"]["receipts"]["rejected"], 0)

    def test_paired_cover_vs_nocover_and_source_separation(self):
        pair = slf.paired_cover_comparison(seed=29, arms=slf.ARMS)
        self.assertTrue(pair["defender_view_identical_at_landing"])

        # Without naval cover, naval damage & naval kills must be strictly zero across all arms.
        for arm in slf.ARMS:
            mn = pair["nocover"][arm]["metrics"]
            self.assertEqual(mn["fire_sources"]["naval_damage_total"], 0)
            self.assertEqual(mn["fire_sources"]["naval_shots_released"], 0)
            self.assertEqual(mn["death_attribution"]["killed_pure_naval"], 0)
            self.assertEqual(mn["death_attribution"]["killed_mixed_naval_lethal"], 0)
            self.assertEqual(mn["death_attribution"]["killed_mixed_land_lethal"], 0)
            self.assertTrue(mn["no_damage"]["no_naval_damage"])

        # With naval cover, chase_shore brings army into actual naval range and takes cannon + escort fire.
        mc_chase = pair["cover"]["chase_shore"]["metrics"]
        self.assertGreater(mc_chase["fire_sources"]["naval_cannon_damage"], 0)
        self.assertGreater(mc_chase["fire_sources"]["naval_escort_damage"], 0)
        self.assertGreater(mc_chase["death_attribution"]["killed_pure_naval"], 0)
        self.assertGreater(pair["deltas"]["chase_shore"]["delta_naval_damage"], 0)
        self.assertEqual(mc_chase["pursuit_and_recall"]["entered_actual_naval_range"], 6)

        # hold avoids pursuit/army loss but pays coastal camp & worker opportunity cost.
        mc_hold = pair["cover"]["hold"]["metrics"]
        self.assertEqual(mc_hold["pursuit_and_recall"]["pursued_count"], 0)
        self.assertTrue(mc_hold["no_damage"]["no_damage_occurred"])
        self.assertFalse(mc_hold["no_damage"]["no_defender_damage_occurred"])
        self.assertGreater(mc_hold["opportunity_cost"]["coastal_structure_land_damage"], 0)
        self.assertEqual(mc_hold["opportunity_cost"]["defender_worker_lost"], 1)
        self.assertEqual(mc_hold["opportunity_cost"]["wood_delivered"], 0)
        self.assertGreater(mc_hold["opportunity_cost"]["decoy_uncontested_s"], 0.0)

        # stop_mid drives off decoys before entering naval range and withdraws unscathed.
        mc_mid = pair["cover"]["stop_mid"]["metrics"]
        self.assertGreater(mc_mid["pursuit_and_recall"]["pursued_count"], 0)
        self.assertEqual(mc_mid["pursuit_and_recall"]["entered_actual_naval_range"], 0)
        self.assertEqual(mc_mid["fire_sources"]["naval_damage_total"], 0)
        self.assertEqual(
            mc_mid["pursuit_and_recall"]["recalled_unscathed"],
            mc_mid["pursuit_and_recall"]["pursued_count"],
        )
        self.assertEqual(mc_mid["opportunity_cost"]["coastal_structure_damage"], 0)
        self.assertGreater(mc_mid["opportunity_cost"]["wood_delivered"], 0)

        # stop_near enters naval range and takes both naval and land fire.
        mc_near = pair["cover"]["stop_near"]["metrics"]
        self.assertEqual(mc_near["pursuit_and_recall"]["entered_actual_naval_range"], 6)
        self.assertGreater(mc_near["fire_sources"]["naval_damage_total"], 0)
        self.assertGreater(mc_near["fire_sources"]["land_damage_to_army"], 0)

        # recall_threat triggers warship_sighted under cover vs damage_taken without cover, recalling safely.
        mc_rec = pair["cover"]["recall_threat"]["metrics"]
        mn_rec = pair["nocover"]["recall_threat"]["metrics"]
        self.assertEqual(mc_rec["pursuit_and_recall"]["recall_triggers"], ["warship_sighted"])
        self.assertEqual(mn_rec["pursuit_and_recall"]["recall_triggers"], ["damage_taken"])
        self.assertEqual(mc_rec["pursuit_and_recall"]["recalled_safely"], 6)
        self.assertEqual(mc_rec["death_attribution"]["total_army_deaths"], 0)
        self.assertGreater(mc_rec["no_damage"]["entered_range_zero_naval_damage_alive"], 0)

    def test_mixed_source_kills_are_separated_by_event_source(self):
        cfg = slf.TrialConfig(case="lure_cover", seed=43)
        row = slf.run_branches(cfg, arms=("stop_near",))[0]
        da = row["metrics"]["death_attribution"]
        self.assertGreater(da["killed_mixed_naval_lethal"], 0)
        self.assertGreater(da["killed_mixed_land_lethal"], 0)
        self.assertEqual(
            da["total_army_deaths"],
            da["killed_pure_naval"]
            + da["killed_mixed_naval_lethal"]
            + da["killed_mixed_land_lethal"]
            + da["killed_pure_land"],
        )


class TestNegativeControlsAndFailures(unittest.TestCase):
    def test_distant_fleet_ambush_prevents_naive_cannon_misattribution(self):
        cfg = slf.TrialConfig(case="distant_fleet_ambush", seed=17)
        row = slf.run_branches(cfg, arms=("chase_shore",))[0]
        m = row["metrics"]
        self.assertTrue(m["amphibious"]["landing_succeeded"])
        self.assertGreater(m["opportunity_cost"]["naval_fleet_value"], 0)
        self.assertEqual(m["fire_sources"]["naval_shots_released"], 0)
        self.assertEqual(m["fire_sources"]["naval_damage_total"], 0)
        self.assertGreater(m["fire_sources"]["land_damage_to_army"], 0)
        self.assertGreater(m["death_attribution"]["killed_pure_land"], 0)
        self.assertEqual(m["death_attribution"]["killed_pure_naval"], 0)
        self.assertGreater(m["death_attribution"]["deaths_near_decoy"], 0)
        self.assertEqual(m["death_attribution"]["deaths_near_decoy_cannon_lethal"], 0)
        self.assertEqual(
            m["death_attribution"]["deaths_near_decoy_zero_naval_dmg"],
            m["death_attribution"]["deaths_near_decoy"],
        )
        self.assertEqual(
            m["death_attribution"]["naive_cannon_overcount"],
            m["death_attribution"]["deaths_near_decoy"],
        )

    def test_landing_sunk_attributes_carrier_loss_and_zero_land_combat(self):
        cfg = slf.TrialConfig(case="landing_sunk", seed=17)
        row = slf.run_branches(cfg, arms=("hold",))[0]
        m = row["metrics"]
        amph = m["amphibious"]
        self.assertFalse(amph["landing_succeeded"])
        self.assertTrue(amph["landing_failed"])
        self.assertEqual(amph["failure_reason"], "carrier_sunk")
        self.assertEqual(amph["boarded"], 2)
        self.assertEqual(amph["unloaded"], 0)
        self.assertEqual(amph["drowned"], 2)
        self.assertEqual(amph["still_aboard"], 0)
        self.assertEqual(amph["transport_sunk"], 1)
        self.assertTrue(m["no_damage"]["no_damage_occurred"])
        self.assertTrue(m["no_damage"]["no_defender_damage_occurred"])
        self.assertLess(m["opportunity_cost"]["net_resource_trade"], 0)

    def test_landing_blocked_attributes_no_landing_receipts(self):
        cfg = slf.TrialConfig(case="landing_blocked", seed=17)
        row = slf.run_branches(cfg, arms=("hold",))[0]
        m = row["metrics"]
        amph = m["amphibious"]
        self.assertFalse(amph["landing_succeeded"])
        self.assertTrue(amph["landing_failed"])
        self.assertEqual(amph["failure_reason"], "unload_blocked")
        self.assertEqual(amph["boarded"], 2)
        self.assertEqual(amph["unloaded"], 0)
        self.assertEqual(amph["drowned"], 0)
        self.assertEqual(amph["still_aboard"], 2)
        self.assertEqual(amph["transport_sunk"], 0)
        self.assertGreater(amph["unload_rejected"], 0)
        self.assertGreater(m["receipts"]["prefix_rejected_reasons"].get("no_landing", 0), 0)
        self.assertTrue(m["no_damage"]["no_damage_occurred"])
        self.assertTrue(m["no_damage"]["no_defender_damage_occurred"])


class TestMirrorTeamsAndCLI(unittest.TestCase):
    def test_exact_horizontal_mirror_across_cases(self):
        for case, arm in (
            ("lure_cover", "chase_shore"),
            ("lure_nocover", "chase_shore"),
            ("distant_fleet_ambush", "chase_shore"),
            ("landing_sunk", "hold"),
            ("landing_blocked", "hold"),
        ):
            fwd = slf.run_branches(slf.TrialConfig(case=case, seed=29, reverse=False), arms=(arm,))[0]
            rev = slf.run_branches(slf.TrialConfig(case=case, seed=29, reverse=True), arms=(arm,))[0]
            self.assertEqual(fwd["metrics"], rev["metrics"], msg=f"mirror mismatch on {case}/{arm}")

    def test_asymmetric_teams_2v1_and_1v2(self):
        for off, dfn in (((2, 5), (7,)), ((2,), (7, 11))):
            pair = slf.paired_cover_comparison(
                seed=29,
                offense_seats=off,
                defense_seats=dfn,
                arms=("stop_mid", "recall_threat", "chase_shore"),
            )
            self.assertTrue(pair["defender_view_identical_at_landing"])
            self.assertGreater(pair["deltas"]["chase_shore"]["delta_naval_damage"], 0)
            self.assertEqual(pair["cover"]["chase_shore"]["metrics"]["receipts"]["rejected"], 0)

    def test_cli_markdown_and_no_overwrite(self):
        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            slf.main(["--mode", "single", "--case", "landing_blocked", "--arm", "hold", "--seed", "17"])
        payload = json.loads(out_buf.getvalue())
        self.assertEqual(payload["branches"][0]["metrics"]["amphibious"]["failure_reason"], "unload_blocked")

        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "pair.json"
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                slf.main(["--mode", "pair", "--seed", "17", "--output", str(target)])
            self.assertTrue(target.exists())
            saved = json.loads(target.read_text(encoding="utf8"))
            self.assertTrue(saved["defender_view_identical_at_landing"])

            # Refuses overwriting existing output file.
            err_buf = io.StringIO()
            with redirect_stderr(err_buf), self.assertRaises(SystemExit) as cm:
                slf.main(["--mode", "pair", "--seed", "17", "--output", str(target)])
            self.assertNotEqual(cm.exception.code, 0)

        # Verify Rules.load() default is self-contained.
        self.assertIn("cannon_galleon", Rules.load().types)


if __name__ == "__main__":
    unittest.main()

"""Offline simulator tests for seat-local bounded fog-of-war tactical features."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from math import isfinite
from pathlib import Path
import unittest

from sim import Grid, Order, Rules, Slot, View, World, arena
from sim.match import Match
from training.sim_env import Environment, PASSIVE
from training.sim_env.session_adapter import SessionAdapter
from training.sim_env.visible_features import (
    COMBAT_CATEGORIES,
    Measured,
    ProjectionConfig,
    SCHEMA_VERSION,
    TACTICAL_CATEGORIES,
    VisibleFeatureProjector,
    classify_spec,
    project_view,
)

STANDARD_RULES = Path(__file__).resolve().parents[1] / "sim" / "standard.json"


def _collect_keys(obj) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.add(k)
            found.update(_collect_keys(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            found.update(_collect_keys(item))
    return found


def _flat_map(obs) -> dict[str, tuple[float, bool]]:
    names, values, mask = obs.flat_features()
    return {name: (val, known) for name, val, known in zip(names, values, mask, strict=True)}


class TestTaxonomyAndValidation(unittest.TestCase):
    def test_reference_and_standard_rules_classify_exhaustively(self):
        for rules in (Rules.load(), Rules.load(STANDARD_RULES)):
            for name, spec in rules.types.items():
                cat = classify_spec(spec)
                self.assertIn(cat, TACTICAL_CATEGORIES, msg=f"unexpected category for {name}")
            self.assertEqual(classify_spec(rules.types["villager"]), "worker")
            self.assertEqual(classify_spec(rules.types["spearman"]), "anti_cavalry")
            self.assertEqual(classify_spec(rules.types["pikeman"]), "anti_cavalry")
            self.assertEqual(classify_spec(rules.types["knight"]), "cavalry")
            self.assertEqual(classify_spec(rules.types["archer"]), "archer")
            self.assertEqual(classify_spec(rules.types["skirmisher"]), "skirmisher")
            self.assertEqual(classify_spec(rules.types["ram"]), "siege")
            self.assertEqual(classify_spec(rules.types["galley"]), "naval")
            self.assertEqual(classify_spec(rules.types["transport"]), "support")
            self.assertEqual(classify_spec(rules.types["castle"]), "defensive_building")
            self.assertEqual(classify_spec(rules.types["barracks"]), "other_building")

    def test_measured_and_config_reject_invalid_values(self):
        with self.assertRaises(ValueError):
            Measured(value=0.0, known=False, reason="missing")
        with self.assertRaises(ValueError):
            Measured(value=None, known=True, reason="")
        with self.assertRaises(ValueError):
            Measured(value=0.0, known=True, reason="should_be_empty")
        with self.assertRaises(ValueError):
            Measured(value=None, known=False, reason="")
        with self.assertRaises(ValueError):
            Measured.of(float("nan"))
        with self.assertRaises(ValueError):
            Measured.of(float("inf"))
        with self.assertRaises(ValueError):
            ProjectionConfig(mobile_memory_ttl_s=-1.0)
        with self.assertRaises(ValueError):
            ProjectionConfig(max_hazards=0)
        with self.assertRaises(ValueError):
            ProjectionConfig(distance_cap=0.0)
        with self.assertRaises(ValueError):
            ProjectionConfig(support_radius=-0.5)

    def test_rejects_world_referee_and_invalid_temporal_inputs(self):
        w = World(Grid.plain(32, 24), [Slot(4, 1), Slot(9, 2)])
        w.spawn(4, "knight", (8, 10))
        w.spawn(9, "villager", (24, 10))
        proj = VisibleFeatureProjector()

        with self.assertRaises(TypeError):
            proj.observe(w)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            project_view({"tick": 0})  # type: ignore[arg-type]

        v0 = w.observe(4)
        obs0 = proj.observe(v0)
        # Same tick & identical view is idempotent
        self.assertEqual(proj.observe(v0), obs0)

        # Different focus point at same tick does not corrupt step history
        obs0_focus = proj.observe(v0, focus_point=(10.0, 10.0))
        self.assertEqual(obs0_focus.support.anchor_pos, (10.0, 10.0))
        self.assertFalse(obs0_focus.damage.recent_hp_loss.known)

        # Conflicting view at same tick raises
        with self.assertRaises(ValueError):
            proj.observe(replace(v0, age=v0.age + 1))

        # Switching seat without reset raises
        with self.assertRaises(ValueError):
            proj.observe(w.observe(9))

        # Advancing then going backwards raises
        w.step()
        v1 = w.observe(4)
        obs1 = proj.observe(v1)
        self.assertEqual(obs1.damage.recent_hp_loss, Measured.of(0.0))
        with self.assertRaises(ValueError):
            proj.observe(v0)

        # Reset allows clean reuse for another seat
        proj.reset()
        obs_seat9 = proj.observe(w.observe(9))
        self.assertEqual(obs_seat9.own.counts["worker"], 1)
        self.assertFalse(obs_seat9.damage.recent_hp_loss.known)


class TestFogOfWarInvariance(unittest.TestCase):
    def test_hidden_enemy_changes_produce_identical_projection(self):
        """Changing hidden enemy units, orders, buildings, resources, and stockpiles
        outside sight must not alter any seat-local feature."""
        projections = []
        dicts = []
        flats = []
        for variant in ("base", "heavy_hidden"):
            grid = Grid.plain(56, 32)
            enemy_stock = (0, 0, 0, 0) if variant == "base" else (9000, 9000, 9000, 9000)
            enemy_techs = () if variant == "base" else ("forging", "scale")
            w = World(
                grid,
                [
                    Slot(3, team=10, stock=(200, 200, 100, 0)),
                    Slot(9, team=10),
                    Slot(17, team=20, age=3, stock=enemy_stock, techs=enemy_techs),
                ],
                seed=101,
            )
            if variant == "heavy_hidden":
                # Spawn hidden units & resources BEFORE visible contacts to perturb referee IDs
                for i in range(6):
                    w.spawn(17, "knight", (48.0, 6.0 + i * 2.0))
                hidden_v = w.spawn(17, "villager", (45.0, 24.0))
                w.spawn(17, "castle", (46.0, 16.0))
                w.resource("gold", (44.0, 10.0), 800)
                w.issue({17: [Order(hidden_v, "build", point=(43.0, 24.0), item="barracks")]})

            # Identical visible battlefield around observer seat 3
            w.spawn(3, "knight", (10.0, 12.0))
            w.spawn(3, "archer", (9.0, 13.0))
            w.spawn(9, "pikeman", (12.0, 12.0))
            w.spawn(17, "spearman", (14.5, 12.0))
            w.spawn(17, "villager", (15.0, 13.0))

            proj = VisibleFeatureProjector()
            step_obs = [proj.observe(w.observe(3))]
            for _ in range(3):
                w.step()
                step_obs.append(proj.observe(w.observe(3)))
            projections.append(step_obs)
            dicts.append([o.to_dict() for o in step_obs])
            flats.append([o.flat_features() for o in step_obs])

        self.assertEqual(projections[0], projections[1])
        self.assertEqual(dicts[0], dicts[1])
        self.assertEqual(flats[0], flats[1])

    def test_contact_handle_renumbering_does_not_leak(self):
        w = World(Grid.plain(40, 24), [Slot(5, 1), Slot(11, 2)])
        w.spawn(5, "knight", (10.0, 10.0))
        w.spawn(11, "spearman", (14.0, 10.0))
        w.spawn(11, "tower", (15.0, 12.0))
        v = w.observe(5)
        self.assertEqual(len(v.visible), 2)

        remapped = replace(
            v,
            visible=tuple(
                replace(c, id=c.id + 9000) for c in reversed(v.visible)
            ),
        )
        self.assertEqual(project_view(v), project_view(remapped))
        self.assertEqual(project_view(v).flat_features(), project_view(remapped).flat_features())

    def test_ally_seat_permutation_and_renumbering_invariance(self):
        """Permuting ally seat IDs, order in view.allies, and which ally owns which
        visible unit must produce identical projections for the observer."""
        results = []
        for ally_a, ally_b in ((4, 29), (29, 4), (2, 105)):
            w = World(
                Grid.plain(48, 28),
                [
                    Slot(11, team=77),
                    Slot(ally_a, team=77),
                    Slot(ally_b, team=77),
                    Slot(19, team=88),
                ],
                seed=7,
            )
            w.spawn(11, "knight", (12.0, 14.0))
            w.spawn(ally_a, "pikeman", (14.0, 14.0))
            w.spawn(ally_a, "tower", (11.0, 11.0))
            w.spawn(ally_b, "archer", (13.0, 15.0))
            w.spawn(19, "cavalry" if False else "knight", (17.0, 14.0))

            v = w.observe(11)
            obs = project_view(v)
            # Also check direct permutation of view.allies tuple
            v_rev_allies = replace(v, allies=tuple(reversed(v.allies)))
            self.assertEqual(obs, project_view(v_rev_allies))
            results.append((obs, obs.to_dict(), obs.flat_features()))

        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])
        self.assertEqual(results[0][0].ally_seat_count, 2)
        self.assertEqual(results[0][0].support.ally_visible_combat_count, Measured.of(2))
        self.assertEqual(results[0][0].support.ally_visible_defensive_cover_count, Measured.of(1))

    def test_asymmetric_teams_ffa_and_nine_seats_no_hardcoded_roster(self):
        # 2v1 asymmetric: two allies (2, 8) vs single AI (13)
        w2v1 = World(Grid.plain(48, 24), [Slot(2, 5), Slot(8, 5), Slot(13, 9)])
        w2v1.spawn(2, "knight", (10.0, 10.0))
        w2v1.spawn(8, "archer", (12.0, 10.0))
        w2v1.spawn(13, "pikeman", (14.0, 10.0))
        obs_ally = project_view(w2v1.observe(2))
        obs_solo = project_view(w2v1.observe(13))
        self.assertEqual(obs_ally.ally_seat_count, 1)
        self.assertEqual(obs_ally.active_enemy_seat_count, Measured.of(1))
        self.assertEqual(obs_ally.support.ally_visible_combat_count, Measured.of(1))
        self.assertEqual(obs_solo.ally_seat_count, 0)
        self.assertEqual(obs_solo.active_enemy_seat_count, Measured.of(2))
        self.assertEqual(obs_solo.enemies.visible_distinct_factions, 2)
        self.assertEqual(obs_solo.support.ally_visible_combat_count, Measured.of(0))
        self.assertEqual(obs_solo.support.nearest_visible_ally_distance, Measured.unknown("no_allies"))

        # 4-way FFA with non-contiguous seat IDs
        wffa = World(Grid.plain(48, 24), [Slot(5), Slot(12), Slot(23), Slot(40)])
        wffa.spawn(5, "scout", (10.0, 10.0))
        wffa.spawn(12, "spearman", (13.0, 10.0))
        wffa.spawn(23, "archer", (14.0, 11.0))
        wffa.spawn(40, "villager", (42.0, 20.0))
        obs_ffa = project_view(wffa.observe(5))
        self.assertEqual(obs_ffa.ally_seat_count, 0)
        self.assertEqual(obs_ffa.active_enemy_seat_count, Measured.of(3))
        self.assertEqual(obs_ffa.enemies.visible_distinct_factions, 2)
        self.assertEqual(obs_ffa.enemies.visible_total, 2)

        # 9-seat asymmetric match (proves no <= 8 seat assumption)
        slots = [
            Slot(1, 100), Slot(2, 100), Slot(3, 100), Slot(4, 100),
            Slot(5, 200), Slot(6, 200), Slot(7, 200),
            Slot(8, None), Slot(9, None),
        ]
        w9 = World(Grid.plain(60, 40), slots)
        for idx, s in enumerate(slots):
            w9.spawn(s.id, "scout", (10.0 + idx * 1.5, 10.0))
        obs_9 = project_view(w9.observe(9))
        self.assertEqual(obs_9.ally_seat_count, 0)
        self.assertEqual(obs_9.active_enemy_seat_count, Measured.of(8))
        self.assertGreaterEqual(obs_9.enemies.visible_distinct_factions, 1)


class TestMemoryTransitionAndRevocation(unittest.TestCase):
    def test_visible_to_memory_to_ttl_expiry_and_reacquisition(self):
        """Real simulator walkthrough: visible -> memory -> mobile TTL revoke ->
        building TTL revoke -> re-acquire in sight."""
        cfg = ProjectionConfig(
            mobile_memory_ttl_s=4.0,
            building_memory_ttl_s=10.0,
            hazard_margin=1.5,
        )
        w = World(Grid.plain(60, 24), [Slot(6, 1), Slot(14, 2)], hz=4)
        scout = w.spawn(6, "scout", (18.0, 12.0))
        # Enemy pikeman and tower are inside scout's sight (9 tiles) at tick 0
        w.spawn(14, "pikeman", (22.0, 12.0))
        w.spawn(14, "tower", (24.0, 12.0))

        proj = VisibleFeatureProjector(config=cfg)

        # 1. Currently visible at tick 0
        obs0 = proj.observe(w.observe(6))
        self.assertEqual(obs0.scout_state, "visible")
        self.assertEqual(obs0.enemies.visible_total, 2)
        self.assertEqual(obs0.enemies.visible_counts["anti_cavalry"], 1)
        self.assertEqual(obs0.enemies.visible_counts["defensive_building"], 1)
        self.assertEqual(obs0.enemies.memory_total, 0)
        self.assertEqual(obs0.hazards.visible_count, 2)
        self.assertEqual(obs0.hazards.memory_count, 0)
        self.assertTrue(all(h.age_s == 0.0 for h in obs0.hazards.items))
        self.assertEqual(obs0.enemies.revoked_since_last, Measured.unknown("no_history"))

        # 2. Move scout far west so both enemy contacts leave sight into view.memory
        w.advance({6: [Order(scout, "move", point=(2.0, 12.0))]}, until=3.0)
        # Keep moving west to ensure complete loss of sight
        while w.observe(6).visible:
            w.step()
        lost_tick = w.tick
        v_mem = w.observe(6)
        self.assertEqual(len(v_mem.visible), 0)
        self.assertEqual(len(v_mem.memory), 2)

        obs_mem = proj.observe(v_mem)
        self.assertEqual(obs_mem.scout_state, "memory_only")
        self.assertEqual(obs_mem.enemies.visible_total, 0)
        self.assertEqual(obs_mem.enemies.nearest_distance, Measured.unknown("no_visible_enemy"))
        self.assertEqual(obs_mem.enemies.memory_total, 2)
        self.assertEqual(obs_mem.enemies.memory_counts["anti_cavalry"], 1)
        self.assertEqual(obs_mem.enemies.memory_counts["defensive_building"], 1)
        self.assertEqual(obs_mem.enemies.expired_memory_count, 0)
        self.assertEqual(obs_mem.enemies.revoked_since_last, Measured.of(0))
        self.assertEqual(obs_mem.hazards.visible_count, 0)
        self.assertEqual(obs_mem.hazards.memory_count, 2)
        self.assertTrue(obs_mem.hazards.nearest_distance.known)
        self.assertTrue(all(h.source == "memory" and h.age_s > 0.0 for h in obs_mem.hazards.items))

        # 3. Advance past mobile_memory_ttl_s (4s) but before building_memory_ttl_s (10s)
        target_t1 = (lost_tick / w.hz) + 5.0
        w.advance(until=target_t1)
        obs_mob_exp = proj.observe(w.observe(6))
        self.assertEqual(obs_mob_exp.scout_state, "memory_only")
        self.assertEqual(obs_mob_exp.enemies.memory_total, 1)
        self.assertEqual(obs_mob_exp.enemies.memory_counts["anti_cavalry"], 0)
        self.assertEqual(obs_mob_exp.enemies.memory_counts["defensive_building"], 1)
        self.assertEqual(obs_mob_exp.enemies.expired_memory_count, 1)
        self.assertEqual(obs_mob_exp.enemies.revoked_since_last, Measured.of(1))
        self.assertEqual(obs_mob_exp.hazards.total_active_count, 1)
        self.assertEqual(obs_mob_exp.hazards.items[0].category, "defensive_building")

        # Next tick should NOT double-count already expired memory
        w.step()
        obs_no_double = proj.observe(w.observe(6))
        self.assertEqual(obs_no_double.enemies.revoked_since_last, Measured.of(0))
        self.assertEqual(obs_no_double.enemies.expired_memory_count, 1)

        # 4. Advance past building_memory_ttl_s (10s): tower also expires
        target_t2 = (lost_tick / w.hz) + 12.0
        w.advance(until=target_t2)
        obs_all_exp = proj.observe(w.observe(6))
        self.assertEqual(obs_all_exp.scout_state, "unscouted")
        self.assertEqual(obs_all_exp.enemies.memory_total, 0)
        self.assertEqual(obs_all_exp.enemies.expired_memory_count, 2)
        self.assertEqual(obs_all_exp.enemies.revoked_since_last, Measured.of(1))
        self.assertEqual(obs_all_exp.hazards.total_active_count, 0)
        self.assertEqual(obs_all_exp.hazards.nearest_distance, Measured.unknown("memory_expired"))

        # 5. Move scout back east to re-acquire contacts
        w.advance({6: [Order(scout, "move", point=(19.0, 12.0))]}, until=target_t2 + 12.0)
        obs_reseen = proj.observe(w.observe(6))
        self.assertEqual(obs_reseen.scout_state, "visible")
        self.assertEqual(obs_reseen.enemies.visible_total, 2)
        self.assertEqual(obs_reseen.enemies.expired_memory_count, 0)
        self.assertEqual(obs_reseen.hazards.visible_count, 2)
        self.assertTrue(all(h.source == "visible" and h.age_s == 0.0 for h in obs_reseen.hazards.items))

    def test_rescouting_empty_ground_revokes_memory_before_ttl(self):
        cfg = ProjectionConfig(mobile_memory_ttl_s=60.0)
        w = World(Grid.plain(60, 24), [Slot(2, 1), Slot(7, 2)], hz=4)
        scout = w.spawn(2, "scout", (16.0, 12.0))
        enemy = w.spawn(7, "spearman", (22.0, 12.0))
        proj = VisibleFeatureProjector(config=cfg)

        self.assertEqual(proj.observe(w.observe(2)).enemies.visible_total, 1)

        # First scout pulls back so spearman enters memory at (22, 12)
        w.advance({2: [Order(scout, "move", point=(4.0, 12.0))]}, until=6.0)
        obs_mem = proj.observe(w.observe(2))
        self.assertEqual(obs_mem.scout_state, "memory_only")
        self.assertEqual(obs_mem.enemies.memory_total, 1)

        # While out of sight, spearman walks far east in fog
        w.advance({7: [Order(enemy, "move", point=(52.0, 12.0))]}, until=14.0)
        self.assertEqual(proj.observe(w.observe(2)).enemies.memory_total, 1)

        # Scout returns to the remembered coordinate (22, 12); spearman is gone
        w.advance({2: [Order(scout, "move", point=(22.0, 12.0))]}, until=28.0)
        obs_cleared = proj.observe(w.observe(2))
        self.assertEqual(obs_cleared.scout_state, "unscouted")
        self.assertEqual(obs_cleared.enemies.memory_total, 0)
        self.assertEqual(obs_cleared.enemies.expired_memory_count, 0)
        self.assertEqual(obs_cleared.enemies.revoked_since_last, Measured.of(1))
        self.assertEqual(obs_cleared.hazards.total_active_count, 0)


class TestUnknownVsKnownZeroAndDamage(unittest.TestCase):
    def test_unscouted_unknown_values_separated_from_known_zero(self):
        w = World(Grid.plain(50, 30), [Slot(3, 1), Slot(8, 2)])
        w.spawn(3, "villager", (6.0, 6.0))
        w.spawn(8, "castle", (44.0, 24.0))
        w.spawn(8, "knight", (40.0, 24.0))

        proj = VisibleFeatureProjector()
        obs0 = proj.observe(w.observe(3))
        self.assertEqual(obs0.schema, SCHEMA_VERSION)
        self.assertTrue(obs0.has_vision)
        self.assertEqual(obs0.scout_state, "unscouted")
        self.assertEqual(obs0.own.counts["cavalry"], 0)
        self.assertEqual(obs0.own.counts["worker"], 1)
        self.assertEqual(obs0.enemies.visible_total, 0)
        self.assertEqual(obs0.enemies.nearest_distance, Measured.unknown("no_visible_enemy"))
        self.assertEqual(obs0.enemies.min_hp_ratio, Measured.unknown("no_visible_enemy"))
        self.assertEqual(obs0.hazards.nearest_distance, Measured.unknown("no_scouted_hazard"))
        self.assertEqual(obs0.damage.recent_hp_loss, Measured.unknown("no_history"))
        self.assertEqual(obs0.own.combat_hp_ratio, Measured.unknown("no_own_combat_units"))

        f0 = _flat_map(obs0)
        self.assertEqual(f0["own_count_cavalry"], (0.0, True))
        self.assertEqual(f0["enemy_visible_total"], (0.0, True))
        self.assertEqual(f0["enemy_nearest_distance"], (0.0, False))
        self.assertEqual(f0["hazard_nearest_distance"], (0.0, False))
        self.assertEqual(f0["own_recent_hp_loss"], (0.0, False))

        w.step()
        obs1 = proj.observe(w.observe(3))
        self.assertEqual(obs1.damage.recent_hp_loss, Measured.of(0.0))
        self.assertEqual(obs1.damage.recent_units_lost, Measured.of(0))
        f1 = _flat_map(obs1)
        self.assertEqual(f1["own_recent_hp_loss"], (0.0, True))
        self.assertEqual(f1["own_recent_units_lost"], (0.0, True))

    def test_no_vision_marks_enemy_and_ally_visibility_unknown(self):
        # Defeated or 0-unit seat with explicit focus_point has no vision
        v = View(
            tick=4,
            hz=4,
            owner=3,
            allies=(3, 7),
            stock=(0, 0, 0, 0),
            age=1,
            pop=0,
            limit=5,
            techs=(),
            own=(),
            visible=(),
            memory=(),
            resources=(),
            active_players=(3, 7, 11),
        )
        obs = project_view(v, focus_point=(10.0, 10.0))
        self.assertFalse(obs.has_vision)
        self.assertEqual(obs.enemies.nearest_distance, Measured.unknown("no_vision"))
        self.assertEqual(obs.support.ally_visible_combat_count, Measured.unknown("no_vision"))
        self.assertEqual(obs.support.nearest_visible_ally_distance, Measured.unknown("no_vision"))

    def test_real_combat_hp_loss_death_and_foundation_non_damage(self):
        w = World(Grid.plain(40, 24), [Slot(2, 1, stock=(0, 300, 0, 0)), Slot(9, 2)], hz=4)
        victim = w.spawn(2, "archer", (12.0, 12.0))
        builder = w.spawn(2, "villager", (4.0, 4.0))
        w.spawn(9, "tower", (16.0, 12.0))

        proj = VisibleFeatureProjector()
        obs0 = proj.observe(w.observe(2))
        self.assertEqual(obs0.damage.damaged_unit_count, 0)
        self.assertEqual(obs0.damage.missing_hp_total, 0.0)
        self.assertFalse(obs0.damage.recent_hp_loss.known)

        # Start building an own house (unfinished foundation must NOT count as damaged)
        receipt = w.issue({2: [Order(builder, "build", point=(7.0, 4.0), item="house")]})
        self.assertEqual(receipt[0][2], "")

        saw_damage = False
        saw_death = False
        for _ in range(80):
            w.step()
            obs = proj.observe(w.observe(2))
            if victim in w.units and obs.damage.recent_hp_loss.known and obs.damage.recent_hp_loss.value > 0:
                saw_damage = True
                self.assertGreater(obs.damage.recent_hp_loss_rate.value, 0.0)
                self.assertGreaterEqual(obs.damage.damaged_unit_count, 1)
                self.assertGreater(obs.damage.missing_hp_total, 0.0)
            if obs.damage.recent_units_lost == Measured.of(1):
                saw_death = True
                self.assertGreater(obs.damage.recent_hp_loss.value, 0.0)
                break

        self.assertTrue(saw_damage, "expected archer to take visible HP loss from tower")
        self.assertTrue(saw_death, "expected archer death to register in recent_units_lost")

        # After combat stops and only villager + unfinished/finished house remain safely away:
        w.step()
        obs_calm = proj.observe(w.observe(2))
        self.assertEqual(obs_calm.damage.recent_hp_loss, Measured.of(0.0))
        self.assertEqual(obs_calm.damage.recent_units_lost, Measured.of(0))
        self.assertEqual(obs_calm.damage.damaged_unit_count, 0)

    def test_visible_building_workers_and_unfinished_enemy_foundation(self):
        w = World(
            Grid.plain(40, 24),
            [
                Slot(3, 10),
                Slot(7, 10, stock=(0, 300, 0, 0)),
                Slot(15, 20, age=2, stock=(0, 300, 0, 200)),
            ],
        )
        w.spawn(3, "knight", (12.0, 12.0))
        ally_v = w.spawn(7, "villager", (9.5, 12.0))
        enemy_v = w.spawn(15, "villager", (14.5, 12.0))

        # Before issuing build: 0 visible enemy building workers
        self.assertEqual(project_view(w.observe(3)).enemies.visible_building_workers, 0)

        # Issue build orders for both ally and enemy; BEFORE stepping, hidden order is NOT leaked
        receipts = w.issue(
            {
                7: [Order(ally_v, "build", point=(8.0, 12.0), item="house")],
                15: [Order(enemy_v, "build", point=(16.0, 12.0), item="tower")],
            }
        )
        self.assertTrue(all(r[2] == "" for r in receipts), msg=f"unexpected rejection: {receipts}")
        self.assertEqual(project_view(w.observe(3)).enemies.visible_building_workers, 0)

        # After stepping, both workers visibly build; only enemy worker is counted,
        # and unfinished enemy tower foundation is NOT yet an active firing hazard.
        w.step()
        obs = project_view(w.observe(3))
        self.assertEqual(obs.enemies.visible_building_workers, 1)
        self.assertEqual(obs.enemies.visible_counts["defensive_building"], 1)
        self.assertEqual(obs.hazards.total_active_count, 0)


class TestSupportSystemsBoundingAndMirrors(unittest.TestCase):
    def test_shared_vision_systems_view_and_nearby_support(self):
        w = World(
            Grid.plain(60, 24),
            [Slot(2, team=1), Slot(5, team=1), Slot(9, team=2)],
            systems={"relations": {"shared_vision": True}},
        )
        w.spawn(2, "knight", (10.0, 12.0))
        w.spawn(2, "tower", (8.0, 12.0))
        # Distant ally outside support_radius=6, visible only via shared vision
        w.spawn(5, "pikeman", (42.0, 12.0))
        w.spawn(9, "archer", (46.0, 12.0))

        obs = project_view(w.observe(2), config=ProjectionConfig(support_radius=6.0))
        self.assertTrue(obs.shared_vision_active)
        self.assertEqual(obs.support.own_combat_count, Measured.of(1))
        self.assertEqual(obs.support.own_defensive_cover_count, Measured.of(1))
        self.assertEqual(obs.support.ally_visible_combat_count, Measured.of(0))
        self.assertTrue(obs.support.nearest_visible_ally_combat_distance.known)
        self.assertAlmostEqual(obs.support.nearest_visible_ally_combat_distance.value, 32.0, places=3)
        # Enemy spotted through partner's shared vision is visible
        self.assertEqual(obs.enemies.visible_counts["archer"], 1)

    def test_hazard_bounding_distance_cap_and_json_leak_audit(self):
        w = World(Grid.plain(180, 40), [Slot(1, 1), Slot(2, 2)])
        w.spawn(1, "scout", (10.0, 20.0))
        # Spawn 12 visible enemy hazards around scout
        for i in range(12):
            w.spawn(2, "spearman", (12.0 + (i % 4) * 1.2, 18.0 + (i // 4) * 1.2))
        w.spawn(2, "tower", (18.0, 20.0))

        cfg = ProjectionConfig(max_hazards=5, distance_cap=6.0)
        obs = project_view(w.observe(1), config=cfg)
        self.assertEqual(len(obs.hazards.items), 5)
        self.assertEqual(obs.hazards.total_active_count, 13)
        self.assertEqual(obs.hazards.truncated_count, 8)
        for item in obs.hazards.items:
            self.assertLessEqual(item.distance.value, 6.0)

        # JSON serialization audit: strict finite JSON and no forbidden identity/referee keys
        payload = obs.to_dict()
        encoded = json.dumps(payload, allow_nan=False)
        self.assertIsInstance(encoded, str)
        keys = _collect_keys(payload)
        forbidden = {
            "owner",
            "seat",
            "id",
            "handle",
            "handles",
            "unit_id",
            "world",
            "seed",
            "enemy_stock",
            "order",
            "orders",
            "allies",
            "active_players",
        }
        self.assertTrue(keys.isdisjoint(forbidden), msg=f"unexpected keys leaked: {keys & forbidden}")

        names, values, mask = obs.flat_features()
        self.assertEqual(len(names), len(values))
        self.assertEqual(len(names), len(mask))
        self.assertEqual(len(set(names)), len(names))
        self.assertTrue(all(isfinite(v) for v in values))

    def test_mirror_symmetry_across_multiple_seeds_in_arena(self):
        """Mirrored symmetric Arena seats must produce identical flat_features across seeds."""
        cfg = arena.Arena(arena.Army("knight:2,archer:2"), arena.Army("knight:2,archer:2"), distance=8)
        for seed in (11, 29, 73):
            w_fwd, _ = arena.setup(cfg, seed=seed, reverse=False)
            w_rev, _ = arena.setup(cfg, seed=seed, reverse=True)
            p_fwd = VisibleFeatureProjector()
            p_rev = VisibleFeatureProjector()
            for step in range(4):
                obs_fwd = p_fwd.observe(w_fwd.observe(1))
                obs_rev = p_rev.observe(w_rev.observe(2))
                self.assertEqual(
                    obs_fwd.flat_features(),
                    obs_rev.flat_features(),
                    msg=f"mirror mismatch at seed={seed}, step={step}",
                )
                w_fwd.step()
                w_rev.step()

    def test_integration_with_environment_and_session_adapter_including_fork(self):
        # 1. Environment (2v1 coast match)
        game = Match(teams=(6, 6, 9), terrain="coast", limit_s=60)
        env = Environment(game, agents=(1, 2), opponents={3: PASSIVE}, seed=42, max_steps=3)
        views = env.reset(seed=42)
        p1 = VisibleFeatureProjector()
        obs0 = p1.observe(views[1])
        self.assertEqual(obs0.ally_seat_count, 1)
        self.assertEqual(obs0.active_enemy_seat_count, Measured.of(1))
        step_out = env.step({1: [], 2: []})
        obs1 = p1.observe(step_out[1].next_view)
        self.assertEqual(obs1.damage.recent_hp_loss, Measured.of(0.0))

        # 2. SessionAdapter + fork + deepcopy projector
        adapter = SessionAdapter.match(game, manual=(1, 2), seed=42, max_steps=5)
        p_main = VisibleFeatureProjector()
        p_main.observe(adapter.observe(1))
        branch = adapter.fork()
        p_branch = deepcopy(p_main)

        out_main = adapter.step({1: [], 2: []})
        out_branch = branch.step({1: [], 2: []})
        self.assertEqual(
            p_main.observe(out_main[1].next_view),
            p_branch.observe(out_branch[1].next_view),
        )

    def test_hidden_ally_and_enemy_garrison_do_not_leak(self):
        """Without shared vision, hidden allies outside sight and hidden enemy garrison
        inside a visible town center must not alter the projection."""
        outputs = []
        for extra_hidden in (False, True):
            w = World(Grid.plain(56, 28), [Slot(4, team=1), Slot(8, team=1), Slot(12, team=2)])
            w.spawn(4, "scout", (12.0, 12.0))
            w.spawn(12, "town_center", (18.0, 12.0), garrison=5 if extra_hidden else 0)
            if extra_hidden:
                w.spawn(8, "knight", (48.0, 22.0))
            outputs.append(project_view(w.observe(4)))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0].support.ally_visible_combat_count, Measured.of(0))
        self.assertEqual(
            outputs[0].support.nearest_visible_ally_distance,
            Measured.unknown("no_visible_ally"),
        )
        self.assertEqual(outputs[0].hazards.visible_count, 1)
        self.assertTrue(outputs[0].hazards.items[0].needs_crew)

    def test_standard_rules_own_tech_profile_and_big_jump_revocation(self):
        rules = Rules.load(STANDARD_RULES)
        cfg = ProjectionConfig(mobile_memory_ttl_s=3.0)
        w = World(
            Grid.plain(60, 24),
            [
                Slot(2, 1, age=3, techs=("bloodlines",), civ="cavalry"),
                Slot(9, 2, age=3, techs=("bloodlines",), civ="cavalry"),
            ],
            rules=rules,
            hz=4,
        )
        rider = w.spawn(2, "knight", (18.0, 12.0))
        w.spawn(9, "knight", (22.0, 12.0))
        proj = VisibleFeatureProjector(rules=rules, config=cfg)

        obs0 = proj.observe(w.observe(2))
        # Own knight HP max reflects own researched bloodlines (100 + 20 = 120)
        self.assertEqual(obs0.own.hp_max, 120.0)
        self.assertEqual(obs0.own.hp_ratio, Measured.of(1.0))
        # Enemy knight hp ratio uses public baseline (capped at 1.0, never reading enemy techs)
        self.assertEqual(obs0.enemies.min_hp_ratio, Measured.of(1.0))

        # Move away and jump straight past mobile TTL without intermediate observe()
        w.advance({2: [Order(rider, "move", point=(2.0, 12.0))]}, until=14.0)
        obs_jump = proj.observe(w.observe(2))
        self.assertEqual(obs_jump.scout_state, "unscouted")
        self.assertEqual(obs_jump.enemies.expired_memory_count, 1)
        self.assertEqual(obs_jump.enemies.revoked_since_last, Measured.of(1))

        w.step()
        obs_after = proj.observe(w.observe(2))
        self.assertEqual(obs_after.enemies.revoked_since_last, Measured.of(0))

    def test_allied_memory_and_visible_enemy_death_do_not_trigger_revocation(self):
        cfg = ProjectionConfig(mobile_memory_ttl_s=2.0)
        w = World(Grid.plain(56, 24), [Slot(3, team=1), Slot(7, team=1), Slot(15, team=2)], hz=4)
        scout = w.spawn(3, "knight", (14.0, 12.0))
        w.spawn(7, "pikeman", (18.0, 12.0))
        doomed = w.spawn(15, "villager", (15.5, 12.0), hp=1.0)
        proj = VisibleFeatureProjector(config=cfg)

        obs0 = proj.observe(w.observe(3))
        self.assertEqual(obs0.enemies.visible_total, 1)
        self.assertEqual(obs0.support.ally_visible_combat_count, Measured.of(1))

        # Kill visible enemy villager directly in sight
        w.issue({3: [Order(scout, "attack", w.contact_id(3, doomed))]})
        while doomed in w.units:
            w.step()
        obs_killed = proj.observe(w.observe(3))
        self.assertEqual(obs_killed.enemies.visible_total, 0)
        self.assertEqual(obs_killed.enemies.revoked_since_last, Measured.of(0))

        # Now move away so allied pikeman enters view.memory and ages past TTL
        w.advance({3: [Order(scout, "move", point=(2.0, 12.0))]}, until=14.0)
        v_late = w.observe(3)
        self.assertTrue(any(c.owner == 7 for c in v_late.memory))
        obs_late = proj.observe(v_late)
        self.assertEqual(obs_late.enemies.memory_total, 0)
        self.assertEqual(obs_late.enemies.expired_memory_count, 0)
        self.assertEqual(obs_late.enemies.revoked_since_last, Measured.of(0))
        self.assertEqual(obs_late.hazards.total_active_count, 0)

    def test_invalid_contact_tick_unknown_kind_and_bad_focus_point(self):
        w = World(Grid.plain(32, 24), [Slot(1, 1), Slot(2, 2)])
        w.spawn(1, "knight", (10.0, 10.0))
        w.spawn(2, "spearman", (13.0, 10.0))
        v = w.observe(1)

        with self.assertRaises(ValueError):
            project_view(replace(v, visible=(replace(v.visible[0], tick=v.tick + 1),)))
        with self.assertRaises(ValueError):
            project_view(replace(v, visible=(replace(v.visible[0], kind="nonexistent_unit"),)))
        with self.assertRaises(ValueError):
            project_view(replace(v, own=(replace(v.own[0], kind="nonexistent_unit"),)))
        with self.assertRaises(ValueError):
            project_view(v, focus_point=(float("nan"), 1.0))
        with self.assertRaises(ValueError):
            project_view(v, focus_point=(1.0, 2.0, 3.0))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

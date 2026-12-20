"""Offline tests for SessionAdapter optional World systems command support."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Order, Rules
from sim.systems import (
    CONSTRUCTION_VERBS,
    EXCHANGE_VERBS,
    HEAL,
    OBJECTIVE_VERBS,
    RELATION_VERBS,
    RESIGN,
    SYSTEMS,
)
from training.sim_env import Environment, PASSIVE
from training.sim_env.session_adapter import (
    IntentSpace,
    ORDER_CATEGORIES,
    SYSTEM_MODULE_VERBS,
    SYSTEM_ORDER_CATEGORIES,
    SessionAdapter,
    classify_order,
)

ROOT = Path(__file__).resolve().parents[1]
RULES = Rules.load(ROOT / "sim" / "standard.json")


def systems_scenario(*, hidden_changes: bool = False, locked_teams: bool = False,
                     victory: str = "conquest", resign_allowed: bool = True,
                     systems_override=None):
    units = [
        # Seat 2 (team 10)
        dict(label="v2", owner=2, kind="villager", pos=[8.5, 12.5]),
        dict(label="v2b", owner=2, kind="villager", pos=[9.5, 12.5]),
        dict(label="tc2", owner=2, kind="town_center", pos=[5.0, 12.0], hp=1200),
        dict(label="m2", owner=2, kind="market", pos=[5.0, 20.0]),
        dict(label="cart2", owner=2, kind="trade_cart", pos=[8.5, 20.5]),
        dict(label="monk2", owner=2, kind="monk", pos=[10.5, 11.0]),
        dict(label="mon2", owner=2, kind="monastery", pos=[14.5, 11.5]),
        dict(label="gate2", owner=2, kind="gate", pos=[12.0, 16.0]),
        dict(label="k2", owner=2, kind="knight", pos=[12.5, 11.0], hp=60),
        dict(label="h2", owner=2, kind="house", pos=[5.0, 6.0]),
        # Seat 7 (team 10 partner)
        dict(label="m7", owner=7, kind="market", pos=[20.0, 20.0]),
        dict(label="k7", owner=7, kind="knight", pos=[11.5, 11.0], hp=70),
        # Seat 44 (team 20 opponent)
        dict(label="tc44", owner=44, kind="town_center", pos=[44.0, 22.0]),
        dict(label="k44", owner=44, kind="knight", pos=[40.5, 22.5]),
    ]
    nodes = [dict(label="wood2", kind="wood", pos=[7.5, 14.5], amount=300)]
    if hidden_changes:
        units.insert(0, dict(label="h_bar", owner=44, kind="barracks", pos=[54.5, 26.5]))
        units.insert(1, dict(label="h_arc", owner=44, kind="archer", pos=[52.5, 26.5]))
        nodes.insert(0, dict(label="h_gold", kind="gold", pos=[56.5, 20.5], amount=999111))

    systems = (
        systems_override
        if systems_override is not None
        else dict(
            endgame=dict(detail=True, resign=dict(allowed=resign_allowed, mode="remove")),
            exchange=dict(lot=100, route_min_distance=8.0),
            relations=dict(locked_teams=locked_teams, shared_vision=True, offer_s=10.0, truce_s=10.0),
            construction=dict(allow_unregistered_cancel=False),
            harvest=dict(),
            objectives=dict(
                sites=[dict(id=1, pos=[26.5, 16.5], radius=3.0, capture_s=4.0)],
                relics=[
                    dict(id=1, pos=[10.5, 10.5]),
                    dict(id=2, pos=[52.5, 12.5]),  # unseen in fog at tick 0
                ],
                relic_rules=dict(carriers=["monk"], depositories=["monastery"]),
            ),
            battlefield=dict(healers=dict(monk=dict(range=3.5, rate=8.0))),
        )
    )
    return dict(
        schema="sim.scenario.v1",
        map=dict(width=64, height=32),
        seed=501 if not hidden_changes else 884211,
        hz=4,
        limit_s=60,
        victory=victory,
        systems=systems,
        slots=[
            dict(id=2, team=10, stock=[800, 800, 800, 800], age=3),
            dict(id=7, team=10, stock=[800, 800, 800, 800], age=3),
            dict(id=44, team=20, stock=[800, 800, 800, 800], age=3),
        ],
        units=units,
        nodes=nodes,
    )


class ClassificationAndBoundaryTests(unittest.TestCase):
    def test_classification_covers_all_system_verbs_and_preserves_base_map(self):
        expected_base = {
            "idle", "guard", "move", "assault", "attack",
            "gather", "build", "finish", "renew",
            "train", "research", "cancel", "board", "unload",
        }
        expected_system = (
            {RESIGN, HEAL}
            | set(EXCHANGE_VERBS)
            | set(RELATION_VERBS)
            | set(CONSTRUCTION_VERBS)
            | set(OBJECTIVE_VERBS)
        )
        self.assertEqual(set(ORDER_CATEGORIES), expected_base)
        self.assertEqual(set(SYSTEM_MODULE_VERBS), set(SYSTEMS))
        self.assertEqual(set(SYSTEM_ORDER_CATEGORIES), expected_system)
        self.assertTrue(expected_base.isdisjoint(expected_system))

        for verb in sorted(expected_system):
            self.assertEqual(classify_order(Order(1, verb)), SYSTEM_ORDER_CATEGORIES[verb])
            self.assertEqual(classify_order({"actor": 1, "verb": verb}), SYSTEM_ORDER_CATEGORIES[verb])

        # Module-gated classification: base always allowed, system verbs require owning module.
        self.assertEqual(classify_order(Order(1, "move", point=(1.0, 2.0)), modules=()), "movement")
        for mod, verbs in SYSTEM_MODULE_VERBS.items():
            for verb in verbs:
                self.assertEqual(
                    classify_order(Order(1, verb), modules=(mod,)),
                    SYSTEM_ORDER_CATEGORIES[verb],
                )
                with self.assertRaises(ValueError):
                    classify_order(Order(1, verb), modules=())
                other_mods = tuple(m for m in SYSTEM_MODULE_VERBS if m != mod)
                with self.assertRaises(ValueError):
                    classify_order(Order(1, verb), modules=other_mods)

        with self.assertRaises(ValueError):
            classify_order(Order(1, "buy", item="food"), modules="exchange")
        with self.assertRaises(ValueError):
            classify_order(Order(1, "buy", item="food"), modules=("bogus",))

    def test_legacy_environment_and_intent_space_do_not_accept_system_verbs(self):
        cfg = systems_scenario()
        adapter = SessionAdapter.scenario(cfg, manual=[2, 44], rules=RULES)
        v2 = adapter.observe(2)
        tc2 = next(u.id for u in v2.own if u.kind == "town_center")
        v2_worker = next(u.id for u in v2.own if u.kind == "villager")
        m2 = next(u.id for u in v2.own if u.kind == "market")
        space = adapter.space(2)
        self.assertIsInstance(space, IntentSpace)
        for bad in (
            Order(v2_worker, "repair", tc2),
            Order(m2, "buy", item="food"),
            Order(tc2, "resign"),
        ):
            with self.assertRaises(ValueError):
                space.check([bad])

        # Legacy Environment also rejects system verbs without modifying actions.py/environment.py.
        legacy = Environment(cfg, agents=(2,), opponents={7: PASSIVE, 44: PASSIVE}, rules=RULES)
        lv = legacy.observe(2)
        l_worker = next(u.id for u in lv.own if u.kind == "villager")
        l_tc = next(u.id for u in lv.own if u.kind == "town_center")
        with self.assertRaises(ValueError):
            legacy.step({2: [Order(l_worker, "repair", l_tc)]})


class SessionAdapterSystemsStepAndReloadTests(unittest.TestCase):
    def test_mixed_batch_validation_preserves_intent_space_and_blocks_cross_seat(self):
        cfg = systems_scenario()
        env = SessionAdapter.scenario(cfg, manual=[2, 44], rules=RULES)
        self.assertEqual(set(env.modules), set(SYSTEMS))
        before = env.checksum
        v2 = env.observe(2)
        by_kind = {}
        for u in v2.own:
            by_kind.setdefault(u.kind, []).append(u.id)
        w1, w2 = by_kind["villager"]
        tc2 = by_kind["town_center"][0]
        m2 = by_kind["market"][0]
        cart2 = by_kind["trade_cart"][0]
        monk2 = by_kind["monk"][0]
        gate2 = by_kind["gate"][0]
        k2 = by_kind["knight"][0]
        enemy_raw_id = env.observe(44).own[0].id
        partner_raw_id = (7 << 32) + 1

        # All invalid mixed/system batches must fail atomically with ValueError.
        bad_batches = [
            # Duplicate actor across base + system verb (must NOT bypass!)
            [Order(w1, "move", point=(10.5, 12.5)), Order(w1, "repair", tc2)],
            [Order(tc2, "train", item="villager"), Order(tc2, "rally", point=(10.5, 12.5))],
            # Invalid base order mixed with valid system order (must NOT bypass IntentSpace!)
            [Order(m2, "buy", item="food"), Order(w1, "build", point=(50.0, 25.0), item="house")],
            [
                Order(m2, "buy", item="food"),
                Order(w1, "build", point=(10.0, 14.0), item="house"),
                Order(w2, "build", point=(10.0, 14.0), item="house"),  # colliding footprints
            ],
            # Cross-seat actor and cross-seat targets
            [Order(enemy_raw_id, "resign")],
            [Order(k2, "resign", 44)],
            [Order(w1, "repair", enemy_raw_id)],
            [Order(w1, "repair", partner_raw_id)],
            [Order(monk2, "store_relic", partner_raw_id)],
            [Order(cart2, "trade", enemy_raw_id)],
            [Order(monk2, "heal", enemy_raw_id)],
            # Unknown / unseen relic target
            [Order(monk2, "take_relic", 2)],    # relic 2 is hidden in fog!
            [Order(monk2, "take_relic", 999)],
            # Invalid seat / gate targets & coordinates
            [Order(m2, "tribute", 2, item="food")],
            [Order(m2, "tribute", 99, item="food")],
            [Order(k2, "offer_alliance", 2)],
            [Order(gate2, "gate_allow", 2)],
            [Order(gate2, "gate_allow", 99)],
            [Order(gate2, "gate_lock", 7)],
            [Order(tc2, "rally", point=(999.0, 5.0))],
            [Order(monk2, "drop_relic", point=(float("nan"), 5.0))],
            [Order(tc2, "cancel_job", -1)],
            [Order(m2, "buy", item="food", target=7)],
        ]
        for batch in bad_batches:
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                env.step({2: batch, 44: []}, ticks=1)
            self.assertEqual(env.checksum, before)
            self.assertEqual(env.steps, 0)

        # Disabled module verb is rejected even in a systems session.
        partial = SessionAdapter.scenario(
            systems_scenario(systems_override={"exchange": {}}),
            manual=[2, 44],
            rules=RULES,
        )
        self.assertEqual(partial.modules, ("exchange",))
        pv = partial.observe(2)
        pw = next(u.id for u in pv.own if u.kind == "villager")
        ptc = next(u.id for u in pv.own if u.kind == "town_center")
        with self.assertRaises(ValueError):
            partial.step({2: [Order(pw, "repair", ptc)], 44: []}, ticks=1)
        self.assertEqual(partial.steps, 0)

    def test_real_session_all_system_verbs_rejections_fork_and_reload(self):
        cfg = systems_scenario()
        env = SessionAdapter.scenario(cfg, manual=[2, 44], rules=RULES, max_steps=16)

        v0 = env.observe(2)
        v44 = env.observe(44)
        by_kind = {}
        for u in v0.own:
            by_kind.setdefault(u.kind, []).append(u.id)
        w1, w2 = by_kind["villager"]
        tc2 = by_kind["town_center"][0]
        m2 = by_kind["market"][0]
        cart2 = by_kind["trade_cart"][0]
        monk2 = by_kind["monk"][0]
        mon2 = by_kind["monastery"][0]
        gate2 = by_kind["gate"][0]
        k2 = by_kind["knight"][0]
        k44 = next(u.id for u in v44.own if u.kind == "knight")
        wood_h = v0.resources[0][0]
        partner_m7 = next(c.id for c in v0.visible if c.owner == 7 and c.kind == "market")
        partner_k7 = next(c.id for c in v0.visible if c.owner == 7 and c.kind == "knight")

        # Turn 1: mixed base + system batch across construction, exchange, relations, objectives, harvest.
        s1 = env.step(
            {
                2: [
                    Order(w1, "repair", tc2),
                    Order(w2, "gather", wood_h),
                    Order(tc2, "rally", point=(10.5, 12.5)),
                    Order(m2, "buy", item="food"),
                    Order(cart2, "trade", partner_m7),
                    Order(monk2, "take_relic", 1),
                    Order(gate2, "gate_lock"),
                    Order(k2, "offer_alliance", 44),
                ],
                44: [Order(k44, "offer_truce", 2)],
            },
            ticks=1,
        )
        self.assertTrue(all(r.accepted for r in s1[2].receipts))
        self.assertTrue(s1[44].receipts[0].accepted)
        self.assertEqual(len(s1[2].orders), 8)
        self.assertEqual(s1[2].next_view.stock[0], 900)  # bought 100 food
        self.assertIn((monk2, 1), s1[2].next_view.objectives.own_carried)
        self.assertTrue(any(g[0] == gate2 and g[1] for g in s1[2].next_view.relations.gates))

        # Turn 2: engine rejections alongside valid commands + diplomacy accept/decline + build foundation.
        s2 = env.step(
            {
                2: [
                    Order(m2, "sell", item="wood"),
                    Order(tc2, "train", item="villager"),
                    Order(w2, "build", point=(10.0, 14.0), item="house"),
                    Order(monk2, "drop_relic", point=(10.5, 11.0)),
                    Order(gate2, "gate_allow", 7),
                    Order(k2, "decline_offer", 44),
                    Order(mon2, "rally", point=(16.5, 11.5)),
                    # Engine rejection: w1 is not a market -> not_market
                    Order(w1, "buy", item="stone"),
                ],
                44: [Order(k44, "accept_alliance", 2)],
            },
            ticks=1,
        )
        self.assertEqual(s2[2].receipts[-1].accepted, False)
        self.assertEqual(s2[2].receipts[-1].reason, "not_market")
        self.assertTrue(all(r.accepted for r in s2[2].receipts[:-1]))
        self.assertIn(44, s2[2].next_view.relations.alliances)

        # Turn 3: cancel_build on real foundation + cancel_job + tribute + heal + gate_revoke + break_alliance.
        house_id = next(
            u.id for u in s2[2].next_view.own if u.kind == "house" and not u.finished
        )
        s3 = env.step(
            {
                2: [
                    Order(house_id, "cancel_build"),
                    Order(tc2, "cancel_job", 0),
                    Order(m2, "tribute", 7, item="stone"),
                    Order(monk2, "heal", partner_k7),
                    Order(gate2, "gate_revoke", 7),
                    Order(k2, "break_alliance", 44),
                ],
                44: [],
            },
            ticks=1,
        )
        self.assertTrue(all(r.accepted for r in s3[2].receipts))
        self.assertNotIn(house_id, {u.id for u in s3[2].next_view.own})
        self.assertNotIn(44, s3[2].next_view.relations.alliances)
        self.assertGreater(
            next(c.hp for c in s3[2].next_view.visible if c.id == partner_k7),
            70.0,
        )

        # Turn 4: take relic again, then fork!
        # Branch A stores relic & clears rally & unlocks gate; Branch B resigns!
        env.step({2: [Order(monk2, "take_relic", 1)], 44: []}, ticks=1)
        turn4_checksum = env.checksum
        turn4_obs = env.observe(2)

        branch_resign = env.fork()
        res_out = branch_resign.step({2: [Order(k2, "resign")], 44: []}, ticks=1)
        self.assertTrue(res_out[2].receipts[0].accepted)
        self.assertTrue(res_out[2].defeated)
        self.assertFalse(env.done)  # parent unaffected by forked resignation!

        s5 = env.step(
            {
                2: [
                    Order(monk2, "store_relic", mon2),
                    Order(tc2, "rally", point=None),
                    Order(gate2, "gate_unlock"),
                    Order(k2, "heal", partner_k7),  # engine rejection: cannot_heal
                    Order(m2, "tribute", 44, item="gold"),  # engine rejection: not_partner
                ],
                44: [Order(k44, "offer_truce", 2)],
            },
            ticks=1,
        )
        self.assertTrue(all(r.accepted for r in s5[2].receipts[:3]))
        self.assertEqual(s5[2].receipts[3].reason, "cannot_heal")
        self.assertEqual(s5[2].receipts[4].reason, "not_partner")

        # Turn 6: accept truce, then Turn 7: break truce + withdraw/offer check, and archive round-trip.
        s6 = env.step(
            {
                2: [Order(k2, "accept_truce", 44)],
                44: [],
            },
            ticks=1,
        )
        self.assertTrue(s6[2].receipts[0].accepted)
        self.assertTrue(any(p == 44 for p, _ in s6[2].next_view.relations.truces))

        # Turn 7: break truce, then offer & withdraw_offer (covers all 25 system verbs + dict orders).
        s7 = env.step(
            {
                2: [
                    dict(actor=k2, verb="break_truce", target=44),
                    dict(actor=tc2, verb="cancel_build"),  # engine rejection: already_finished
                ],
                44: [],
            },
            ticks=1,
        )
        self.assertTrue(s7[2].receipts[0].accepted)
        self.assertFalse(s7[2].receipts[1].accepted)
        self.assertEqual(s7[2].receipts[1].reason, "already_finished")
        self.assertFalse(any(p == 44 for p, _ in s7[2].next_view.relations.truces))

        s8 = env.step({2: [Order(k2, "offer_alliance", 44)], 44: []}, ticks=1)
        self.assertTrue(s8[2].receipts[0].accepted)
        s9 = env.step({2: [Order(k2, "withdraw_offer", 44)], 44: []}, ticks=1)
        self.assertTrue(s9[2].receipts[0].accepted)
        self.assertEqual(s9[2].next_view.relations.outgoing, ())

        # Save, verify, replay, rewind to turn 4, and reload full recording.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "systems_session.json"
            sig = env.save(path)
            self.assertEqual(SessionAdapter.verify(path, expected=sig).index, 9)
            frames = SessionAdapter.replay(path, 2, expected=sig)
            self.assertEqual(len(frames), 10)
            rewound = SessionAdapter.load(path, expected=sig, at=4)
            self.assertEqual(rewound.checksum, turn4_checksum)
            self.assertEqual(rewound.observe(2), turn4_obs)
            loaded = SessionAdapter.load(path, expected=sig)
            self.assertEqual(loaded.dumps(), env.dumps())

        # Mixed batch with buy + build still enforces IntentSpace pre-step stock budget under check_intents=True,
        # while check_intents=False allows sequential in-tick purchase then build.
        tight_cfg = systems_scenario()
        tight_cfg["slots"][0]["stock"] = [0, 0, 500, 0]  # 0 wood, 500 gold
        strict_buy = SessionAdapter.scenario(tight_cfg, manual=[2, 44], rules=RULES, check_intents=True)
        sv = strict_buy.observe(2)
        sm2 = next(u.id for u in sv.own if u.kind == "market")
        sw1 = next(u.id for u in sv.own if u.kind == "villager")
        with self.assertRaises(ValueError):
            strict_buy.step(
                {2: [Order(sm2, "buy", item="wood"), Order(sw1, "build", point=(10.0, 14.0), item="house")], 44: []},
                ticks=1,
            )
        relaxed_buy = SessionAdapter.scenario(tight_cfg, manual=[2, 44], rules=RULES, check_intents=False)
        rv = relaxed_buy.observe(2)
        rm2_b = next(u.id for u in rv.own if u.kind == "market")
        rw1_b = next(u.id for u in rv.own if u.kind == "villager")
        rb_step = relaxed_buy.step(
            {2: [Order(rm2_b, "buy", item="wood"), Order(rw1_b, "build", point=(10.0, 14.0), item="house")], 44: []},
            ticks=1,
        )
        self.assertTrue(all(r.accepted for r in rb_step[2].receipts))

        # Check_intents=False also works with system rejections & conflict receipts.
        relaxed = SessionAdapter.scenario(
            systems_scenario(locked_teams=True, resign_allowed=False),
            manual=[2, 44],
            rules=RULES,
            check_intents=False,
        )
        rk2 = next(u.id for u in relaxed.observe(2).own if u.kind == "knight")
        rm2 = next(u.id for u in relaxed.observe(2).own if u.kind == "market")
        r_step = relaxed.step(
            {
                2: [Order(rk2, "offer_alliance", 44), Order(rm2, "resign")],
                44: [],
            },
            ticks=1,
        )
        self.assertEqual([r.reason for r in r_step[2].receipts], ["teams_locked", "disabled"])

    def test_hidden_enemy_changes_do_not_leak_in_systems_session(self):
        a = SessionAdapter.scenario(systems_scenario(hidden_changes=False), manual=[2], rules=RULES, max_steps=3)
        b = SessionAdapter.scenario(systems_scenario(hidden_changes=True), manual=[2], rules=RULES, max_steps=3)
        self.assertEqual(a.observe(2), b.observe(2))
        m2 = next(u.id for u in a.observe(2).own if u.kind == "market")
        monk2 = next(u.id for u in a.observe(2).own if u.kind == "monk")
        for batch in (
            {2: [Order(m2, "buy", item="food"), Order(monk2, "take_relic", 1)]},
            {2: [Order(monk2, "drop_relic")]},
            {2: []},
        ):
            self.assertEqual(a.step(batch)[2], b.step(batch)[2])
        self.assertTrue(a.done and b.done)
        self.assertIn("systems", a.report())
        self.assertNotEqual(a.report()["players"]["44"], b.report()["players"]["44"])


if __name__ == "__main__":
    unittest.main()

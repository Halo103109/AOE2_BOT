"""Offline tests for the verified Session-backed multi-seat training adapter."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sim import Order, Rules
from sim.arena import Arena, Army
from sim.match import Match
from sim.session.codec import digest
from training.sim_env.session_adapter import (
    IntentSpace,
    Limits,
    ORDER_CATEGORIES,
    ReplayError,
    SessionAdapter,
    classify_order,
)

ROOT = Path(__file__).resolve().parents[1]


def duel_scenario(*, hidden_changes: bool = False, fatal: bool = False, limit_s: float = 24):
    units = [
        dict(label="rider", owner=2, kind="knight", pos=[8.5, 8.5], hp=8 if fatal else 100),
        dict(label="worker", owner=2, kind="villager", pos=[6.5, 11.5]),
        dict(label="ally", owner=7, kind="scout", pos=[10.5, 10.5]),
        dict(label="foe", owner=44, kind="knight", pos=[9.5 if fatal else 12.5, 8.5], hp=8 if fatal else 100),
    ]
    nodes = [dict(label="near_wood", kind="wood", pos=[7.5, 12.5], amount=300)]
    orders = []
    if hidden_changes:
        units.insert(0, dict(label="hidden_base", owner=44, kind="town_center", pos=[50.0, 22.0]))
        units.insert(1, dict(label="hidden_scout", owner=44, kind="scout", pos=[45.5, 20.5]))
        nodes.insert(0, dict(label="hidden_gold", kind="gold", pos=[47.5, 18.5], amount=778891))
        orders.extend(
            [
                dict(owner=44, actor="hidden_scout", verb="move", point=[54.5, 24.5]),
                dict(owner=44, actor="hidden_base", verb="train", item="villager"),
            ]
        )
    slots = [
        dict(id=2, team=10, stock=[500, 500, 200, 200]),
        dict(id=7, team=10, stock=[200, 200, 0, 0]),
        dict(id=44, team=20, stock=[500, 500, 200, 200]),
    ]
    return dict(
        schema="sim.scenario.v1",
        map=dict(width=64, height=32),
        seed=883139 if hidden_changes else 187,
        hz=4,
        limit_s=limit_s,
        victory="last_standing" if fatal else "sandbox",
        slots=slots,
        units=units,
        nodes=nodes,
        orders=orders,
    )


def mutate_archive(raw: bytes, mutator) -> bytes:
    envelope = json.loads(raw)
    body = envelope["payload"]
    mutator(body)
    envelope["sha256"] = digest(body)
    return json.dumps(envelope, separators=(",", ":")).encode("utf8")


class StepCounterPolicy:
    def __init__(self, start: int = 0):
        self.calls = start

    def __call__(self, view):
        self.calls += 1
        if not view.own:
            return []
        actor = view.own[0]
        return [Order(actor.id, "move", point=(actor.pos[0], actor.pos[1] + (-0.5) ** self.calls))]


class FailingPolicy:
    def __call__(self, view):
        raise RuntimeError("policy crashed")


class AdapterCoreTests(unittest.TestCase):
    def test_order_categories_cover_all_verbs_without_layout_assumptions(self):
        expected_verbs = {
            "idle", "guard", "move", "assault", "attack",
            "gather", "build", "finish", "renew",
            "train", "research", "cancel", "board", "unload",
        }
        self.assertEqual(set(ORDER_CATEGORIES), expected_verbs)
        self.assertEqual(classify_order(Order(1, "attack", 2)), "combat")
        self.assertEqual(classify_order({"actor": 99, "verb": "gather", "target": -1}), "economy")
        self.assertEqual(classify_order(Order(1, "train", item="villager")), "production")
        with self.assertRaises(ValueError):
            classify_order(Order(1, "teleport"))

    def test_match_arena_scenario_reset_partial_seats_and_many_players(self):
        # 2v1 asymmetric match: seats 1 & 2 manual teammates vs built-in AI seat 3.
        cfg = Match(teams=(6, 6, 9), strategies=("rush", "balanced", "boom"), terrain="coast", limit_s=60)
        env = SessionAdapter.match(cfg, manual=[1, 2], seed=42, max_steps=3)
        self.assertEqual(env.seats, (1, 2, 3))
        self.assertEqual(env.manual, (1, 2))
        self.assertEqual(env.required, (1, 2))
        initial = env.observations()
        self.assertEqual(set(initial), {1, 2})
        self.assertEqual(initial[1].allies, (1, 2))
        with self.assertRaises(ValueError):
            env.observe(3)

        worker = next(u for u in initial[1].own if u.kind == "villager")
        food = next(n for n in initial[1].resources if n[1] == "food")
        out = env.step({1: [Order(worker.id, "gather", food[0])], 2: []})
        self.assertEqual(set(out), {1, 2})
        self.assertTrue(out[1].receipts[0].accepted)
        self.assertEqual(out[1].receipts[0].verb, "gather")
        self.assertIsNone(out[1].reward)
        self.assertEqual(env.steps, 1)

        # Reset returns to tick 0 with identical deterministic initial observations.
        restarted = env.reset(seed=42)
        self.assertEqual(env.steps, 0)
        self.assertEqual(env.tick, 0)
        self.assertEqual(restarted, initial)

        # 8-player stress layout with partial external seats.
        eight = SessionAdapter.match(
            Match(teams=(1, 1, 2, 2, 3, 3, 4, 4), limit_s=30),
            manual=[2, 5, 8],
            seed=7,
            max_steps=2,
        )
        self.assertEqual(eight.seats, (1, 2, 3, 4, 5, 6, 7, 8))
        self.assertEqual(eight.required, (2, 5, 8))
        step_eight = eight.step({2: [], 5: [], 8: []})
        self.assertEqual(set(step_eight), {2, 5, 8})
        for hidden_seat in (1, 3, 4, 6, 7):
            with self.assertRaises(ValueError):
                eight.observe(hidden_seat)

        # Arena with one manual seat and one native tactic seat.
        fight = SessionAdapter.arena(
            Arena(Army("knight:2", "charge"), Army("pikeman:3", "focus"), distance=6, limit_s=20),
            manual=[1],
            seed=11,
            max_steps=4,
        )
        self.assertEqual(fight.required, (1,))
        knight = fight.observe(1).own[0]
        attacks = fight.space(1).attacks(knight.id)
        self.assertTrue(attacks)
        res = fight.step({1: [attacks[0]]})
        self.assertTrue(res[1].receipts[0].accepted)
        self.assertEqual(fight.receipts(1), res[1].receipts)

        # Scenario file with non-contiguous seat IDs (2, 7) and no embedded path in JSON.
        shore_path = ROOT / "sim" / "examples" / "shore.json"
        shore = SessionAdapter.scenario(shore_path, max_steps=2)
        self.assertEqual(shore.seats, (2, 7))
        self.assertEqual(shore.required, (2, 7))
        self.assertNotIn(str(shore_path).encode(), shore.dumps())
        shore.step({2: [], 7: []})
        self.assertEqual(shore.steps, 1)

        # FFA islands match with 0 external seats followed by mid-game takeover.
        ffa = SessionAdapter.match(
            Match(teams=(None, None, None), terrain="islands", limit_s=30),
            manual=(),
            seed=23,
            max_steps=3,
        )
        self.assertEqual(ffa.manual, ())
        self.assertEqual(ffa.step(), {})
        ffa.control(manual=[3])
        self.assertEqual(ffa.required, (3,))
        self.assertEqual(ffa.observe(3).allies, (3,))
        step_ffa = ffa.step({3: []})
        self.assertEqual(set(step_ffa), {3})

    def test_alternating_commands_dict_orders_and_fog_receipts(self):
        cfg = duel_scenario()
        env = SessionAdapter.scenario(cfg, manual=[2, 44])
        self.assertEqual(env.seats, (2, 7, 44))
        self.assertEqual(env.required, (2, 44))

        # Turn 1: seat 2 gathers wood and attacks visible enemy; seat 44 moves.
        v2 = env.observe(2)
        rider2, worker2 = v2.own
        wood_handle = v2.resources[0][0]
        atk2 = env.space(2).attacks(rider2.id)[0]
        point = [14.5, 10.5]
        s1 = env.step(
            {
                2: [atk2, dict(actor=worker2.id, verb="gather", target=wood_handle)],
                44: [dict(actor=env.observe(44).own[0].id, verb="move", point=point)],
            },
            ticks=2,
        )
        point[0] = 1.0  # Mutating caller list must not affect committed orders.
        self.assertEqual(s1[44].orders[0].point, (14.5, 10.5))
        self.assertTrue(all(r.accepted for r in s1[2].receipts))
        self.assertTrue(s1[44].receipts[0].accepted)
        self.assertEqual(env.tick, 2)

        # Turn 2: seat 2 holds; seat 44 switches to guard.
        s2 = env.step({2: [], 44: [Order(env.observe(44).own[0].id, "guard")]}, ticks=2)
        self.assertEqual(s2[2].orders, ())
        self.assertEqual(s2[2].receipts, ())
        self.assertEqual(s2[44].orders[0].verb, "guard")
        self.assertTrue(s2[44].receipts[0].accepted)

        # Simultaneous build collision passes IntentSpace for both seats; second gets masked "rejected".
        collide_cfg = dict(
            schema="sim.scenario.v1",
            map=dict(width=32, height=24),
            hz=4,
            limit_s=12,
            slots=[dict(id=5, stock=[0, 100, 0, 0]), dict(id=19, stock=[0, 100, 0, 0])],
            units=[
                dict(label="w1", owner=5, kind="villager", pos=[10.5, 10.5]),
                dict(label="w2", owner=19, kind="villager", pos=[14.5, 10.5]),
            ],
        )
        collide = SessionAdapter.scenario(collide_cfg, manual=[5, 19])
        w5 = collide.observe(5).own[0].id
        w19 = collide.observe(19).own[0].id
        c_step = collide.step(
            {
                5: [Order(w5, "build", point=(12, 12), item="house")],
                19: [Order(w19, "build", point=(12, 12), item="house")],
            },
            ticks=1,
        )
        self.assertTrue(c_step[5].receipts[0].accepted)
        self.assertFalse(c_step[19].receipts[0].accepted)
        self.assertEqual(c_step[19].receipts[0].reason, "rejected")

        # Opt-out of IntentSpace pre-check exposes engine-level rejection receipts cleanly.
        relaxed = SessionAdapter.scenario(cfg, manual=[2], check_intents=False)
        knight_id = relaxed.observe(2).own[0].id
        r_step = relaxed.step({2: [Order(knight_id, "idle"), Order(knight_id, "guard")]}, ticks=1)
        self.assertEqual([r.reason for r in r_step[2].receipts], ["conflict", "conflict"])
        self.assertFalse(any(r.accepted for r in r_step[2].receipts))

    def test_invalid_commands_and_runtime_failures_are_atomic(self):
        policy = StepCounterPolicy()
        env = SessionAdapter.scenario(duel_scenario(), manual=[2], policies={44: policy})
        before_checksum = env.checksum
        before_view = env.observe(2)
        rider, worker = before_view.own
        ally_contact = next(c.id for c in before_view.visible if c.owner == 7)
        raw_enemy_id = (44 << 32) + 1

        bad_batches = [
            {},
            {2: [], 7: []},
            {True: []},
            {2: "not-a-list"},
            {2: {"actor": rider.id, "verb": "idle"}},
            {2: [Order(rider.id, "attack", ally_contact)]},
            {2: [Order(rider.id, "attack", raw_enemy_id)]},
            {2: [Order(raw_enemy_id, "guard")]},
            {2: [Order(worker.id, "gather", -99)]},
            {2: [Order(rider.id, "move", point=(float("nan"), 5.0))]},
            {2: [Order(rider.id, "move", point=(999.0, 5.0))]},
            {2: [Order(rider.id, "guard", item="unexpected")]},
            {2: [Order(rider.id, "idle"), Order(rider.id, "guard")]},
            {2: [Order(rider.id, "unknown_verb")]},
        ]
        for attempt in bad_batches:
            with self.subTest(attempt=attempt), self.assertRaises((ValueError, TypeError)):
                env.step(attempt)
            self.assertEqual(env.checksum, before_checksum)
            self.assertEqual(env.observe(2), before_view)
            self.assertEqual(env.steps, 0)
            self.assertEqual(env.tick, 0)

        for bad_ticks in (0, -2, False, 1.5):
            with self.assertRaises(ValueError):
                env.step({2: []}, ticks=bad_ticks)
        self.assertEqual(env.checksum, before_checksum)

        # Callback exception rolls back atomically.
        crashing = SessionAdapter.scenario(duel_scenario(), manual=[2], policies={44: FailingPolicy()})
        snap_sum = crashing.checksum
        with self.assertRaises(RuntimeError):
            crashing.step({2: [Order(crashing.observe(2).own[0].id, "guard")]})
        self.assertEqual(crashing.checksum, snap_sum)
        self.assertEqual(crashing.steps, 0)

        # Entity budget exceeded inside Session.step rolls back callbacks & state atomically.
        # Scenario has 3 players + 4 units + 1 node = 8 entities; building a house exceeds 8.
        tight = SessionAdapter.scenario(
            duel_scenario(), manual=[2], policies={44: StepCounterPolicy()}, limits=Limits(entities=8)
        )
        before_tight = (tight.dumps(), tight.observe(2), tight.receipts(2))
        build_order = Order(tight.observe(2).own[1].id, "build", point=(5, 13), item="house")
        with self.assertRaisesRegex(ReplayError, "entity budget"):
            tight.step({2: [build_order]}, ticks=1)
        self.assertEqual((tight.dumps(), tight.observe(2), tight.receipts(2)), before_tight)
        self.assertEqual(tight.steps, 0)

    def test_hidden_enemy_changes_do_not_affect_seat_observations(self):
        base = SessionAdapter.scenario(duel_scenario(hidden_changes=False), manual=[2], max_steps=3)
        changed = SessionAdapter.scenario(duel_scenario(hidden_changes=True), manual=[2], max_steps=3)
        self.assertEqual(base.observe(2), changed.observe(2))

        rider = base.observe(2).own[0]
        worker = base.observe(2).own[1]
        wood = base.observe(2).resources[0][0]
        atk = base.space(2).attacks(rider.id)[0]
        script = [
            {2: [atk, Order(worker.id, "gather", wood)]},
            {2: []},
            {2: [Order(rider.id, "guard")]},
        ]
        for batch in script:
            out_base = base.step(batch)
            out_changed = changed.step(batch)
            self.assertEqual(out_base[2], out_changed[2])

        self.assertTrue(base.done and changed.done)
        # Outer caller requests raw report only after episode ends; global worlds do differ.
        self.assertNotEqual(base.report()["players"]["44"], changed.report()["players"]["44"])

    def test_seat_isolation_control_handoff_fork_and_post_episode_report(self):
        cfg = Match(teams=(1, 2), strategies=("rush", "balanced"), limit_s=60)
        env = SessionAdapter.match(cfg, manual=[1], seed=19, max_steps=4)
        port1 = env.seat(1)
        self.assertEqual(port1.seat, 1)
        self.assertEqual(port1.observe(), env.observe(1))
        self.assertIsInstance(port1.space(), IntentSpace)
        # Seat 2 belongs to built-in AI; cannot read its view, receipts, space or handle.
        for fn in (env.observe, env.receipts, env.space, env.seat):
            with self.assertRaises(ValueError):
                fn(2)
        # Raw report is blocked while episode is still running.
        with self.assertRaises(ValueError):
            env.report()

        env.step({1: []})

        # Invalid control changes fail atomically.
        with self.assertRaises(ValueError):
            env.control(manual=[1, 1])
        with self.assertRaises(ValueError):
            env.control(manual=[1], policies={1: StepCounterPolicy()})
        captured = []
        with self.assertRaises(TypeError):
            env.control(manual=[1], policies={2: lambda v: captured.append(v)})
        self.assertEqual(env.manual, (1,))

        # Fork and take over both seats on the branch without affecting parent.
        branch = env.fork(manual=[1, 2], max_steps=6)
        self.assertEqual(env.manual, (1,))
        self.assertEqual(branch.manual, (1, 2))
        branch.step({1: [], 2: []})
        self.assertEqual(env.steps, 1)
        self.assertEqual(branch.steps, 2)

        # Hand seat 1 back to native AI and take manual control of seat 2 on parent.
        env.control(manual=[2])
        self.assertEqual(env.required, (2,))
        with self.assertRaises(ValueError):
            port1.observe()  # Revoked immediately upon control transfer!
        port2 = env.seat(2)
        self.assertEqual(port2.observe().owner, 2)

        while not env.done:
            env.step({2: []})
        self.assertTrue(env.truncated and not env.terminated)
        self.assertEqual(env.truncation_reason, "max_steps")
        raw = env.report()
        self.assertEqual(raw["status"], "running")
        self.assertEqual(set(raw["players"]), {"1", "2"})
        # Native AI resumed seat 1 and spent resources or produced after handoff.
        self.assertGreater(sum(raw["players"]["1"]["totals"].get("spent", (0,))), 0)

    def test_terminal_vs_truncation_timeout_not_defeat_and_resume(self):
        # 1. Natural termination takes priority over max_steps on the same step.
        lethal = SessionAdapter.scenario(duel_scenario(fatal=True, limit_s=2), manual=[2, 44], max_steps=1)
        # Remove ally so seat 2 vs seat 44 ends immediately when both knights kill each other.
        cfg = duel_scenario(fatal=True, limit_s=2)
        cfg["units"] = [u for u in cfg["units"] if u["owner"] in (2, 44) and u["kind"] == "knight"]
        cfg["slots"] = [s for s in cfg["slots"] if s["id"] in (2, 44)]
        lethal = SessionAdapter.scenario(cfg, manual=[2, 44], max_steps=1)
        actions = {
            seat: lethal.space(seat).attacks(lethal.observe(seat).own[0].id)
            for seat in lethal.required
        }
        res = lethal.step(actions, ticks=8)
        self.assertTrue(lethal.done and lethal.terminated and not lethal.truncated)
        self.assertEqual(lethal.truncation_reason, "")
        self.assertEqual(lethal.required, ())
        for seat in (2, 44):
            self.assertTrue(res[seat].terminated and not res[seat].truncated)
            self.assertTrue(res[seat].defeated)
            self.assertIsNone(res[seat].reward)
        self.assertEqual(lethal.report()["status"], "draw")
        with self.assertRaises(ValueError):
            lethal.step({})
        with self.assertRaises(ValueError):
            lethal.resume(extra_steps=2)

        # 2. Simulator timeout is truncation, NEVER defeat!
        timed = SessionAdapter.scenario(duel_scenario(limit_s=0.5), manual=[2, 44], max_steps=10)
        t_res = timed.step({2: [], 44: []}, ticks=2)
        self.assertTrue(timed.done and timed.truncated and not timed.terminated)
        self.assertEqual(timed.truncation_reason, "timeout")
        for seat in (2, 44):
            self.assertTrue(t_res[seat].truncated and not t_res[seat].terminated)
            self.assertFalse(t_res[seat].defeated)
        self.assertEqual(timed.report()["status"], "timeout")
        self.assertEqual(timed.report()["winners"], [])
        with self.assertRaises(ValueError):
            timed.resume(extra_steps=2)

        # 3. External max_steps truncation can be resumed cleanly.
        capped = SessionAdapter.scenario(duel_scenario(limit_s=10), manual=[2], max_steps=2)
        capped.step({2: []}, ticks=1)
        out2 = capped.step({2: []}, ticks=1)
        self.assertTrue(capped.done and capped.truncated and not capped.terminated)
        self.assertEqual(capped.truncation_reason, "max_steps")
        self.assertFalse(out2[2].defeated)
        self.assertEqual(capped.report()["tick"], 2)
        with self.assertRaises(ValueError):
            capped.step({2: []})

        views = capped.resume(extra_steps=2)
        self.assertEqual(set(views), {2})
        self.assertFalse(capped.done)
        with self.assertRaises(ValueError):
            capped.report()  # Blocked again once resumed!
        with self.assertRaises(ValueError):
            capped.resume(max_steps=2, extra_steps=1)
        with self.assertRaises(ValueError):
            capped.resume(max_steps=2)
        capped.step({2: []}, ticks=1)
        self.assertEqual(capped.steps, 3)
        capped.resume(max_steps=5)
        self.assertEqual(capped.max_steps, 5)
        capped.resume()
        self.assertIsNone(capped.max_steps)

        # 4. Defeated manual teammate leaves required while remaining ally continues.
        team_cfg = duel_scenario(fatal=True, limit_s=10)
        team_cfg["units"] = [u for u in team_cfg["units"] if u["owner"] != 2]
        team_env = SessionAdapter.scenario(team_cfg, manual=[2, 7], max_steps=3)
        step1 = team_env.step({2: [], 7: []}, ticks=1)
        self.assertTrue(step1[2].defeated)
        self.assertFalse(step1[7].defeated)
        self.assertFalse(team_env.done)
        self.assertEqual(team_env.required, (7,))
        with self.assertRaises(ValueError):
            team_env.step({2: [], 7: []})
        step2 = team_env.step({7: []}, ticks=1)
        self.assertEqual(step2[2].orders, ())
        self.assertTrue(step2[2].defeated)

    def test_save_load_rewind_fork_consistency_and_archive_security(self):
        policy = StepCounterPolicy()
        env = SessionAdapter.arena(
            Arena(Army("knight:2", "charge"), Army("pikeman:3", "focus"), distance=6, limit_s=30),
            manual=[1],
            policies={2: policy},
            seed=43,
            max_steps=6,
        )
        self.assertEqual(policy.calls, 0)
        env.step({1: [Order(env.observe(1).own[0].id, "guard")]}, ticks=2)
        turn1_obs = env.observe(1)
        turn1_checksum = env.checksum
        env.step({1: []}, ticks=3)
        env.step({1: []}, ticks=3)
        self.assertEqual(policy.calls, 0)  # Original template never mutated.

        with TemporaryDirectory() as temp:
            path = Path(temp) / "session.json"
            sig = env.save(path)
            with self.assertRaises(FileExistsError):
                env.save(path)
            self.assertEqual(SessionAdapter.verify(path, expected=sig).index, 3)
            frames = SessionAdapter.replay(path, 1, expected=sig)
            self.assertEqual(len(frames), 4)
            self.assertTrue(all(f.view.owner == 1 for f in frames))

            # Loading without policies converts previously-callback seat 2 to manual (no callback loaded).
            manual_all = SessionAdapter.load(path, expected=sig)
            self.assertEqual(manual_all.manual, (1, 2))
            self.assertEqual(manual_all.required, (1, 2))

            # Full restore with re-attached local policy matches continued live session identically.
            resumed = SessionAdapter.load(path, expected=sig, policies={2: StepCounterPolicy(3)}, max_steps=6)
            self.assertEqual(resumed.manual, (1,))
            self.assertEqual(resumed.steps, 3)
            self.assertEqual(resumed.observe(1), env.observe(1))
            env.step({1: []}, ticks=2)
            resumed.step({1: []}, ticks=2)
            self.assertEqual(env.dumps(), resumed.dumps())

            # Roll back to turn 1 and replay identical steps -> exact same checksum/archive.
            rewound = SessionAdapter.load(path, expected=sig, at=1, policies={2: StepCounterPolicy(1)}, max_steps=6)
            self.assertEqual(rewound.steps, 1)
            self.assertEqual(rewound.observe(1), turn1_obs)
            self.assertEqual(rewound.checksum, turn1_checksum)
            rewound.step({1: []}, ticks=3)
            rewound.step({1: []}, ticks=3)
            rewound.step({1: []}, ticks=2)
            self.assertEqual(rewound.dumps(), env.dumps())

            # Roll back to turn 1 and branch with different control & actions.
            branch = SessionAdapter.load(path, expected=sig, at=1, manual=[1, 2], max_steps=6)
            self.assertEqual(branch.required, (1, 2))
            branch.step({1: [], 2: [Order(branch.observe(2).own[0].id, "idle")]}, ticks=3)
            self.assertNotEqual(branch.checksum, env.checksum)

            # Resetting a loaded adapter works purely from embedded JSON without touching disk.
            with patch.object(Path, "open", side_effect=AssertionError("unexpected file access")):
                fresh_views = rewound.reset(seed=43)
            self.assertEqual(rewound.steps, 0)
            self.assertEqual(set(fresh_views), {1})

        # Security: reject embedded paths, callbacks, tampered data and bad digests.
        blob = env.dumps()
        with self.assertRaises(ReplayError):
            SessionAdapter.loads(blob, expected="wrong-digest")
        for key in ("config", "rules", "book"):
            bad = mutate_archive(blob, lambda body, k=key: body["start"].update({k: "/etc/passwd"}))
            with patch.object(Path, "open", side_effect=AssertionError("unexpected file access")):
                with self.assertRaises(ReplayError):
                    SessionAdapter.loads(bad)
        for mutator in (
            lambda b: b["start"].update(mode="builtins.eval"),
            lambda b: b.update(policies={"2": "StepCounterPolicy"}),
            lambda b: b["frames"][0].update(callback="malicious"),
            lambda b: b["frames"][0]["orders"]["1"].append({"actor": 1, "verb": "idle"}),
        ):
            with self.assertRaises(ReplayError):
                SessionAdapter.loads(mutate_archive(blob, mutator))
        for raw in (b'{"x":NaN}', b'{"a":1,"a":2}', b"{}", b"not-json"):
            with self.assertRaises(ReplayError):
                SessionAdapter.loads(raw)

    def test_projectile_in_flight_fork_is_independent(self):
        cfg = Arena(Army("galley"), Army("transport"), terrain="water", distance=5.5, hz=4, interval=0.25, limit_s=5)
        rules_doc = Rules.load().export()
        rules_doc["types"]["galley"]["accuracy"] = 1
        env = SessionAdapter.arena(cfg, manual=[1, 2], rules=Rules.from_dict(rules_doc))
        env.step({1: env.space(1).attacks(env.observe(1).own[0].id), 2: []})
        saved = env.dumps()
        victim = env.observe(2).own[0]
        retreat = env.fork()
        move = Order(victim.id, "move", point=(victim.pos[0] + 4, victim.pos[1]))
        for idx in range(3):
            retreat.step({1: [], 2: [move] if idx == 0 else []})
            env.step({1: [], 2: []})
        self.assertLess(env.observe(2).own[0].hp, victim.hp)
        self.assertEqual(retreat.observe(2).own[0].hp, victim.hp)
        self.assertEqual(SessionAdapter.loads(saved).observe(2).own[0], victim)


if __name__ == "__main__":
    unittest.main()

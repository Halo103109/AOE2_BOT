"""Public SIM 4628b3e barriers only. No episode runner, weights or private inputs."""
from dataclasses import asdict, replace
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from tools.task_model import PlanCandidate, ReceiptStatus, UnitOrderSpec as Spec
from whole_game import DOMAINS

PIN = "9b296621c2c0248b516ebb423a23cb5c678577c71c0f4871d45b5c16d63170af"
available = find_spec("sim") is not None and find_spec("sim.startup") is not None
if available:
    from sim import startup
    available = startup.ENGINE == PIN
if available:
    from sim.match import openings
    from sim.session import Session
    from sim.session.orders import executed
    from training.loop.runner import Runner
    from training.loop.trace import Payments
    from whole_game.host import WholeGame

CONFIG = dict(limit_s=60)
ALL = dict.fromkeys(DOMAINS, "policy")


def game(*, modes=None, book=None, **options):
    return WholeGame({**CONFIG, **options}, seed=17, book=book,
                     modes={1: ALL} if modes is None else modes)


def step(g, choose=None, *, ticks=1, **kwargs):
    return g.step(g.beat, {1: choose} if choose else {}, ticks=ticks, **kwargs)[1]


def reasons(row):
    return [event.reason for event in row.events]


def actor(g, uid, seat=1):
    return next(u for u in g.frame(seat).view.own if u.id == uid)


def reply(row, uid):
    found, = (r for r in row.replies if r.command.order.actor == uid)
    return found


def scout_order(scout, point=(30.5, 33.5)):
    return Spec(scout.id, "move", point=point)


@skipUnless(available, "requires AOE2_sim 4628b3e on PYTHONPATH")
class PublicSteps(TestCase):
    def test_all_off_and_shadow_equal_frozen_runner_every_frame(self):
        baseline = Runner(CONFIG, {k: dict(kind="base") for k in (1, 2)},
                          seed=17, family="public", salt="whole")
        off = game(modes={})
        shadow = game(modes={1: dict.fromkeys(DOMAINS, "shadow")})

        def suggest(f):
            tc, _, _, _, scout = f.view.own[:5]
            return [f.wait("production", tc.id, "save", 18),
                    f.claim("scouting", "east", 18, scout_order(scout))]

        for ticks in (1, 2, 3, 6):
            baseline.step(ticks=ticks)
            step(off, ticks=ticks)
            log = step(shadow, suggest, ticks=ticks)
            self.assertEqual(reasons(log), ["shadow", "shadow"])
            self.assertFalse(log.grants)
            self.assertTrue(all(r.command.source == "rule" for r in log.replies))
            for host in (off, shadow):
                self.assertEqual(host._session.checksum, baseline.session.checksum)
                self.assertEqual(host._session.referee_events(), baseline.session.referee_events())
                for k in (1, 2):
                    old = baseline.session.frame(k)
                    self.assertEqual(host.frame(k), old)
                    self.assertEqual(host.frame(k).view.commands, old.view.commands)
                    self.assertEqual([r.serial for r in host.frame(k).receipts],
                                     [r.serial for r in old.receipts])
        self.assertEqual(off.seconds[1, "production", "rule"], 6)
        self.assertEqual(shadow.seconds[1, "scouting", "shadow"], 6)

    def test_wait_and_scout_between_wakes(self):
        g = game()
        tc, builder, _, _, scout = g.frame(1).view.own
        initial = g.frame(1).view.stock

        def once(f):
            return [f.wait("production", tc.id, "save", 24),
                    f.claim("scouting", "east", 24, scout_order(scout))]

        x = scout.pos[0]
        for i in range(4):
            row = step(g, once if not i else None, ticks=2)
            self.assertEqual(row.awake, i == 0)
            self.assertEqual({e.blocked.verb for e in row.events if e.blocked}, {"train", "guard"})
            self.assertEqual(actor(g, tc.id).queue, ())
            self.assertEqual(g.frame(1).view.stock[0], initial[0])
            self.assertEqual(g.frame(2).view.own[0].queue, ("villager",))
            self.assertEqual(actor(g, scout.id).order.verb, "move")
            self.assertGreater(actor(g, scout.id).pos[0], x)
            x = actor(g, scout.id).pos[0]
            if i == 0:
                r = reply(row, scout.id)
                self.assertEqual((r.serial, r.receipt.status), ((1, 0), ReceiptStatus.ACCEPTED))
                self.assertEqual(r.receipt.lease_grant_seq, row.grants[scout.id].lease.grant_seq)
                self.assertEqual(reply(row, builder.id).command.source, "rule")
            else:
                self.assertNotIn(scout.id, [r.command.order.actor for r in row.replies])
        self.assertEqual(g.seconds[1, "production", "policy"], 4)
        self.assertAlmostEqual(x, 24.7, places=5)

    def test_paid_production_and_research_share_one_queue(self):
        book = openings()
        book["start"].extend([["mill", 0, -5], ["lumber_camp", 0, 6]])
        for domain, verb, item, cost in (("production", "train", "villager", 50),
                                         ("upgrade", "research", "feudal", 500)):
            with self.subTest(domain=domain):
                g = game(book=book, stock=(550, 200, 100, 150))
                s = g._session
                before = [s.observe(k) for k in s.seats]
                tc = before[0].own[0].id
                ledger = Payments(before, s.referee_events())
                start = len(s.referee_events())
                row = step(g, lambda f: [
                    f.claim(domain, item, 30, Spec(tc, verb, item=item)),
                    f.wait("production" if domain == "upgrade" else "upgrade", tc, "save", 30)])
                self.assertIn("actor-conflict", reasons(row))
                self.assertEqual(actor(g, tc).queue, (item,))
                self.assertEqual(g.frame(1).view.stock[0], 550 - cost)
                issued = [asdict(r.command.order) for r in row.replies]
                charges, = ledger.attribute([dict(issued=issued, tick=0, seat=1)],
                                            s.referee_events()[start:], [s.observe(k) for k in s.seats])
                self.assertEqual(charges[0]["cost"], [cost, 0, 0, 0])
                self.assertEqual(reply(row, tc).command.source, "policy")
                for op in ("interrupt_pause", "resume", "revoke"):
                    row = step(g, lambda f: [f.change(f.grants[tc], op)])
                    self.assertNotIn(tc, [r.command.order.actor for r in row.replies])
                    self.assertEqual(actor(g, tc).queue, (item,))
                self.assertNotIn(tc, row.grants)

    def test_economy_construction_payment_and_worker_scope(self):
        g = game()
        _, builder, worker, other, _ = g.frame(1).view.own
        wood = next(n[0] for n in g.frame(1).view.resources if n[1] == "wood")
        row = step(g, lambda f: [
            f.claim("economy", "wood", 20, Spec(worker.id, "gather", wood)),
            f.claim("construction", "shelter", 20,
                    Spec(builder.id, "build", point=(16, 39), item="house")),
            f.claim("economy", "food", 20, Spec(builder.id, "gather", -1))], ticks=2)
        self.assertIn("actor-conflict", reasons(row))
        self.assertEqual(reply(row, other.id).command.source, "rule")
        self.assertTrue(reply(row, builder.id).accepted)
        self.assertNotIn(("house", (12, 34)), g._governors[1].placements[1])
        site = actor(g, builder.id).order.target
        self.assertEqual(actor(g, site).pos, (16, 39))
        self.assertEqual(actor(g, worker.id).order.target, wood)
        self.assertNotEqual(actor(g, worker.id).pos, worker.pos)
        self.assertEqual(g.frame(1).view.stock[1], 175)
        row = step(g, lambda f: [f.change(f.grants[builder.id], "interrupt_pause")])
        self.assertEqual(actor(g, builder.id).order.verb, "idle")
        self.assertEqual(actor(g, worker.id).order.target, wood)
        resumed = PlanCandidate("finish", (Spec(builder.id, "finish", site),))
        row = step(g, lambda f: [f.change(f.grants[builder.id], "resume", candidate=resumed)])
        self.assertTrue(reply(row, builder.id).accepted)
        self.assertEqual(actor(g, builder.id).order.target, site)
        self.assertEqual(g.frame(1).view.stock[1], 175)

    def test_guard_keeps_sim_targeting_and_other_seat_attack(self):
        book = openings()
        book["start"][-1] = ["scout", 17.5, -0.5]
        g = game(book=book)
        left, right = (g.frame(k).view.own[-1] for k in (1, 2))
        row = step(g, lambda f: [f.claim("tactics", "defend", 8, Spec(left.id, "guard"))])
        self.assertTrue(reply(row, left.id).accepted)
        self.assertEqual(actor(g, left.id).order.verb, "guard")
        self.assertEqual(actor(g, right.id, 2).order.verb, "attack")
        self.assertLess(actor(g, right.id, 2).hp, right.hp)
        self.assertIn("attack", [e.blocked.verb for e in row.events if e.blocked])

    def test_renew_pause_resume_revoke_and_stale_authority(self):
        g = game()
        tc, *_, scout = g.frame(1).view.own
        uid = scout.id
        saved = []

        def begin(f):
            saved.append(f.claim("scouting", "explore", 10, scout_order(scout)))
            return [saved[0], f.wait("production", tc.id, "save", 30)]

        first = step(g, begin)
        initial, waiting = first.grants[uid], first.grants[tc.id]

        def renew(f):
            self.assertEqual(f.replies, first.replies)
            return [f.change(initial, "renew", ttl=22)]

        row = step(g, renew)
        renewed = row.grants[uid]
        self.assertEqual(renewed.expires, 23)
        self.assertGreater(renewed.lease.grant_seq, initial.lease.grant_seq)
        self.assertFalse(row.replies)
        row = step(g, lambda f: [f.change(initial, "revoke"),
                                 f.change(renewed, "continue_current")])
        self.assertIn("stale-grant", reasons(row))
        self.assertFalse(row.replies)
        row = step(g, lambda f: [f.change(renewed, "interrupt_pause")])
        paused = row.grants[uid]
        self.assertEqual(reply(row, uid).command.order.verb, "guard")
        pos = actor(g, uid).pos
        step(g)
        self.assertEqual(actor(g, uid).pos, pos)
        detour = PlanCandidate("return", (scout_order(scout, (18.5, 26.5)),))
        row = step(g, lambda f: [f.change(paused, "resume", candidate=detour)])
        active = row.grants[uid]
        self.assertGreater(active.lease.grant_seq, paused.lease.grant_seq)
        self.assertEqual(active.target, detour.orders[0])
        self.assertNotEqual(actor(g, uid).pos, pos)
        row = step(g, lambda f: [f.change(active, "revoke")])
        revoked = next(e.grant.lease for e in row.events if e.reason == "revoke")
        self.assertGreater(revoked.revoke_seq, active.lease.grant_seq)
        self.assertGreater(reply(row, uid).receipt.lease_grant_seq, revoked.revoke_seq)
        self.assertEqual(reply(row, uid).command.source, "fallback")
        self.assertEqual(actor(g, uid).order.verb, "guard")
        self.assertNotIn(uid, row.grants)
        row = step(g, lambda f: [saved[0], f.change(active, "renew", ttl=99)],
                   faults={1: [active]})
        self.assertTrue({"stale-fault", "stale-grant", "stale-beat"} <= set(reasons(row)))
        self.assertEqual(row.grants, {tc.id: waiting})
        self.assertEqual(actor(g, tc.id).queue, ())
        row = step(g, lambda f: [f.change(waiting, "yield_to_base")])
        self.assertEqual(reply(row, tc.id).command.source, "rule")
        self.assertEqual(actor(g, tc.id).queue, ("villager",))

    def test_deadline_clips_barrier_and_denies_late_renewal(self):
        g = game()
        tc = g.frame(1).view.own[0].id
        row = step(g, lambda f: [f.wait("production", tc, "food", 3)], ticks=6)
        self.assertEqual((row.ticks, g.beat.tick), (3, 3))
        grant = row.grants[tc]
        row = step(g, lambda f: [f.change(grant, "renew", ttl=9)])
        self.assertTrue({"expired", "stale-grant"} <= set(reasons(row)))
        self.assertEqual(reply(row, tc).command.source, "rule")
        self.assertFalse(row.grants)

    def test_timeout_is_scoped_and_rejected_order_never_retries(self):
        g = game()
        tc, *_, scout = g.frame(1).view.own
        uid = scout.id
        row = step(g, lambda f: [f.wait("production", tc.id, "save", 15),
                                 f.claim("scouting", "go", 15, scout_order(scout))])
        waiting = row.grants[tc.id]
        row = step(g, faults={1: [row.grants[uid]]})
        self.assertEqual(row.modes["scouting"], "fallback")
        self.assertEqual(row.grants[tc.id], waiting)
        self.assertEqual(reply(row, uid).command.source, "fallback")
        self.assertEqual(actor(g, uid).order.verb, "guard")
        row = step(g)
        self.assertEqual(row.grants[uid].phase, "paused")
        self.assertEqual(g.seconds[1, "scouting", "fallback"], .5)
        self.assertFalse(row.replies)
        # A syntactically valid destination can fail in the kernel.
        bad = PlanCandidate("invalid", (scout_order(scout, (-1, 0)),))
        row = step(g, lambda f: [f.change(f.grants[uid], "resume", candidate=bad)])
        rc = reply(row, uid)
        self.assertEqual((rc.receipt.status, rc.reason, rc.serial),
                         (ReceiptStatus.REJECTED, "invalid_destination", None))
        row = step(g)
        self.assertIn("host-rejected", reasons(row))
        self.assertEqual(row.grants[tc.id], waiting)
        self.assertFalse(row.replies)

    def test_reload_rejects_same_tick_previous_generation_and_clears_inbox(self):
        g = game()
        tc, *_, scout = g.frame(1).view.own
        uid = scout.id
        row = step(g, lambda f: [f.claim("scouting", "go", 10, scout_order(scout)),
                                 f.wait("production", tc.id, "save", 30)])
        paused = step(g, lambda f: [f.change(row.grants[uid], "interrupt_pause")])
        self.assertTrue(reply(paused, uid).accepted)
        g.save()
        old, requests = g.beat, []

        def future(f):
            requests.append(f.wait("production", tc.id, "save", 10))
            return requests

        step(g, future)
        g.reload()
        self.assertEqual(old.tick, g.beat.tick)
        self.assertNotEqual(old.generation, g.beat.generation)
        with self.assertRaisesRegex(ValueError, "closed-beat"):
            g.step(old)

        def after(f):
            self.assertEqual(f.replies, ())
            self.assertFalse(f.grants)
            return [requests[0], f.change(paused.grants[uid], "renew", ttl=30)]

        row = step(g, after, faults={1: [paused.grants[uid]]})
        self.assertFalse(row.grants)
        self.assertIn("stale-beat", reasons(row))
        self.assertIn("stale-grant", reasons(row))
        self.assertEqual(reply(row, tc.id).command.source, "rule")

    def test_one_payment_when_two_tcs_and_rule_want_the_last_food(self):
        book = openings()
        book["start"].append(["town_center", 0, 8])
        g = game(book=book, stock=(50, 200, 100, 150))
        a, b = [u.id for u in g.frame(1).view.own if u.kind == "town_center"]
        row = step(g, lambda f: [f.claim("production", "grow", 6, Spec(uid, "train", item="villager"))
                                 for uid in (b, a)])
        conflicts = [e for e in row.events if e.reason == "budget-conflict"]
        self.assertEqual([e.actor for e in conflicts], [a, a])
        self.assertIsNotNone(conflicts[0].request)
        self.assertEqual(conflicts[1].blocked.verb, "train")
        self.assertEqual(actor(g, a).queue, ())
        self.assertEqual(actor(g, b).queue, ("villager",))
        self.assertEqual(g.frame(1).view.stock[0], 0)

    def test_two_seat_barrier_ownership_and_no_second_step(self):
        g = game(modes={1: ALL, 2: ALL})
        start = g.beat
        one, two = (g.frame(k).view.own[0].id for k in (1, 2))
        calls, first = [], []
        original = Session.step

        def observe_commit(session, batch, **kwargs):
            self.assertEqual(calls, [1, 2])
            self.assertEqual(tuple(batch), (1, 2))
            calls.append("commit")
            return original(session, batch, **kwargs)

        def choose(f):
            calls.append(f.view.owner)
            self.assertEqual(f.view.tick, 0)
            with self.assertRaisesRegex(ValueError, "busy"):
                g.step(start)
            if f.view.owner == 1:
                first.append(f.wait("production", one, "save", 10))
                return first
            return [first[0], f.wait("production", one, "steal", 10),
                    f.claim("production", "grow", 10, Spec(two, "train", item="villager"))]

        with patch.object(Session, "step", observe_commit):
            rows = g.step(start, {2: choose, 1: choose}, ticks=2)
            with self.assertRaisesRegex(ValueError, "closed-beat"):
                g.step(start)
        self.assertEqual(calls, [1, 2, "commit"])
        self.assertEqual(g.beat.tick, 2)
        self.assertTrue({"wrong-seat", "unavailable-actor"} <= set(reasons(rows[2])))
        self.assertEqual(actor(g, one).queue, ())
        self.assertEqual(actor(g, two, 2).queue, ("villager",))
        self.assertEqual(reply(rows[2], two).receipt.seat, 2)
        foreign = rows[1].grants[one]
        row = g.step(g.beat, {2: lambda f: [f.change(foreign, "revoke")]},
                     faults={2: [foreign]})[2]
        self.assertEqual(row.grants[two], rows[2].grants[two])
        self.assertIn("stale-fault", reasons(row))

    def test_bad_domain_permissions_unsupported_actor_and_conflicts(self):
        g = game(modes={1: dict(ALL, tactics="unsupported", upgrade="rule",
                                lifecycle="shadow")})
        tc, worker, other, _, scout = g.frame(1).view.own
        row = step(g, lambda f: [
            f.claim("tactics", "attack", 10, Spec(scout.id, "guard")),
            f.wait("trade", tc.id, "fake", 10),
            f.wait("upgrade", tc.id, "fake", 10),
            f.claim("production", "walk", 10, Spec(tc.id, "move", point=(5, 5))),
            f.wait("production", scout.id, "train", 10),
            f.wait("production", tc.id, "short", 0),
            f.claim("construction", "field", 10, Spec(worker.id, "build", point=(12, 34), item="farm")),
            f.claim("construction", "house", 10, Spec(worker.id, "build", point=(12, 34), item="house")),
            f.claim("construction", "same", 10, Spec(other.id, "build", point=(12, 34), item="house")),
            f.wait("production", tc.id, "save", 10)])
        self.assertTrue({"unsupported", "rule", "wrong-domain", "wrong-producer", "bad-ttl",
                         "unsupported-site", "site-conflict"} <= set(reasons(row)))
        self.assertEqual(row.modes["tactics"], "unsupported")
        self.assertEqual(set(row.grants), {tc.id, worker.id})
        self.assertEqual(reply(row, scout.id).command.source, "rule")
        row = step(g, lambda f: [f.change(row.grants[tc.id], "revoke")])
        self.assertIn("shadow", reasons(row))
        self.assertEqual(actor(g, tc.id).queue, ())

    def test_partial_proposals_do_not_commit(self):
        g = game()
        tc = g.frame(1).view.own[0].id
        before = g._session.checksum

        def timeout(frame):
            raise TimeoutError

        with self.assertRaises(TimeoutError):
            g.step(g.beat, {1: lambda f: [f.wait("production", tc, "save", 30)],
                            2: timeout})
        self.assertEqual(g._session.checksum, before)
        self.assertEqual(reply(step(g), tc).command.source, "rule")


@skipUnless(available, "requires AOE2_sim 4628b3e on PYTHONPATH")
class FaultInjection(TestCase):
    """Injected faults exercise rejection paths only. They are not evidence of host effects."""

    def test_lost_actor_and_reused_id_need_a_new_grant(self):
        from sim.model import amended
        from whole_game.authority import Proposal
        g = game()
        scout = g.frame(1).view.own[-1]
        row = step(g, lambda f: [f.claim("scouting", "go", 10, scout_order(scout))])
        old = row.grants[scout.id]
        view = g.frame(1).view
        state, rules = g._states[1], g._governors[1].rules
        missing = amended(view, own=tuple(u for u in view.own if u.id != scout.id))
        lost = Proposal(state, g.beat, missing, rules, (), (), 1)
        self.assertFalse(lost.grants or lost.writes)
        back = Proposal(state, replace(g.beat, tick=2), amended(view, tick=2), rules, (), (), 1)
        back.apply([back.frame().change(old, "renew", ttl=30)])
        self.assertFalse(back.grants or back.writes)
        back.apply([back.frame().claim("scouting", "new", 6, scout_order(scout))])
        self.assertGreater(back.grants[scout.id].unit_generation, old.unit_generation)

    def test_duplicate_missing_and_replayed_serial_fail_closed_after_one_write(self):
        original = Session.receipts
        for fault in ("duplicate", "missing", "old"):
            with self.subTest(fault=fault):
                g = game()

                def corrupt(session, seat):
                    raw = original(session, seat)
                    if seat != 1 or not raw:
                        return raw
                    if fault == "duplicate":
                        return (*raw, raw[0])
                    first = raw[0]
                    serial = (1, -1) if fault == "old" else None
                    return (executed(first.actor, first.verb, True, "", serial), *raw[1:])

                with patch.object(Session, "receipts", corrupt):
                    with self.assertRaisesRegex(ValueError, "receipt|serial"):
                        step(g)
                self.assertEqual(g.frame(1).step.index, 1)
                with self.assertRaisesRegex(ValueError, "invalidated"):
                    step(g)

    def test_archived_reply_does_not_reopen_a_revoked_grant(self):
        g = game()
        scout = g.frame(1).view.own[4]
        row = step(g, lambda f: [f.claim("scouting", "go", 20, scout_order(scout))])
        previous = reply(row, scout.id)
        step(g, lambda f: [f.change(row.grants[scout.id], "revoke")])
        g._feedback[1] = (previous,)
        with self.assertRaisesRegex(ValueError, "stale-reply"):
            step(g)
        self.assertEqual(g.frame(1).step.index, 2)
        self.assertNotIn(scout.id, g._states[1].grants)

    def test_unavailable_host_and_changed_assignment_never_advance(self):
        with patch.object(startup, "ENGINE", "unverified"):
            with self.assertRaisesRegex(ValueError, "unsupported-sim"):
                game()
        with self.assertRaisesRegex(ValueError, "unsupported-controller"):
            game(terrain="islands")
        g = game()
        g._session.control(manual=[1])
        with self.assertRaisesRegex(ValueError, "writer"):
            step(g)
        self.assertEqual(g.frame(1).step.index, 0)


def early_wave():
    book = openings()
    for plan in book["plans"].values():
        plan["wave"] = 1
    return book


def observed(frame):
    """Compare policy inputs across matches, normalizing only the fresh match UUID."""
    beat = replace(frame.beat, match_id="pair")
    replies = tuple(replace(r, command=replace(
        r.command, beat=replace(r.command.beat, match_id="pair"))) for r in frame.replies)
    return replace(frame, beat=beat, replies=replies), frame.view.commands


@skipUnless(available, "requires AOE2_sim 4628b3e on PYTHONPATH")
class HostRegressions(TestCase):
    def test_no_blind_sweep_even_without_a_claim_preserve_off_and_shadow(self):
        for mode in ("rule", "shadow", "policy"):
            with self.subTest(mode=mode):
                g = game(book=early_wave(), modes={1: {"production": mode}})
                scout = g.frame(1).view.own[4].id
                seen = []
                for _ in range(2):
                    step(g, lambda f: seen.append(f) or ())
                frame = seen[1]
                self.assertFalse(frame.view.visible or frame.view.memory)
                orders = [r.command.order for r in frame.replies if r.command.order.actor == scout]
                current = next(u.order for u in frame.view.own if u.id == scout)
                if mode == "policy":
                    self.assertEqual(orders, [])
                    self.assertNotEqual(current.verb, "assault")
                    self.assertNotIn(scout, {i for i, _, _ in frame.view.commands})
                else:
                    self.assertEqual(orders, [current])
                    self.assertEqual((current.verb, current.point), ("assault", (52, 30.5)))
                self.assertTrue(any(e["event"] == "spawn" and e.get("owner") == 2
                                    and e.get("pos") == (52, 34) for e in g._session.referee_events()))

    def test_native_coast_different_hidden_starts_identical_policy_inputs(self):
        # Two unmodified match layouts. Map widths differ but the seat Views are equal.
        games = [game(book=early_wave(), terrain="coast", spacing=n) for n in (36, 44)]
        self.assertEqual([g._session._native[1].opponents for g in games],
                         [((52, 15),), ((60, 15),)])
        for _ in range(4):
            inputs = []
            for g in games:
                step(g, lambda f: inputs.append(observed(f)) or (), ticks=2)
                self.assertFalse(g.frame(1).view.visible or g.frame(1).view.memory)
            self.assertEqual(*inputs)
            self.assertEqual(*(g.frame(1) for g in games))

    def test_only_hidden_start_moved_on_same_map_until_real_contact(self):
        from sim import match
        layout = match._layout

        def fixture(x):
            # Vary only the second opening anchor during setup. Session, sight,
            # both Governors, commands and all physics run without any patches.
            def shifted(*args):
                grid, homes = layout(*args)
                homes[2] = (x, homes[2][1])
                return grid, homes

            with patch.object(match, "_layout", shifted):
                return game(book=early_wave())

        near, far = games = fixture(46), fixture(56)
        self.assertEqual(near._session.terrain, far._session.terrain)
        self.assertEqual([g.frame(2).view.own[0].pos for g in games], [(46, 34), (56, 34)])
        for _ in range(11):
            inputs = []
            for g in games:
                self.assertFalse(g.frame(1).view.visible or g.frame(1).view.memory)
                step(g, lambda f: inputs.append(observed(f)) or (), ticks=2)
            self.assertEqual(*inputs)
            self.assertEqual(near.frame(1).orders, far.frame(1).orders)
            self.assertEqual(near.frame(1).view.commands, far.frame(1).view.commands)
        self.assertEqual(near.beat.tick, 22)
        targets = {e.id for e in near.frame(1).view.visible}
        self.assertTrue(targets)
        self.assertFalse(far.frame(1).view.visible or far.frame(1).view.memory)
        for g in games:
            step(g, ticks=2)
        attack, = [o for o in near.frame(1).orders if o.verb == "attack"]
        self.assertIn(attack.target, targets)
        self.assertFalse(any(o.verb in ("attack", "assault") for o in far.frame(1).orders))

    def test_rejected_is_public_occupied_is_referee_only(self):
        g = game()
        tc, worker = g.frame(1).view.own[:2]
        spec = Spec(worker.id, "build", point=tc.pos, item="house")
        row = step(g, lambda f: [f.claim("construction", "blocked", 8, spec)])
        r = reply(row, worker.id)
        self.assertEqual((r.accepted, r.serial, r.reason, r.receipt.reason),
                         (False, None, "rejected", "rejected"))
        seen = []
        step(g, lambda f: seen.append(f) or ())
        self.assertEqual(seen[0].replies, row.replies)
        events = [e for e in g._session.referee_events() if e["event"] == "rejected"
                  and e["actor"] == worker.id]
        self.assertEqual([e["reason"] for e in events], ["occupied"])

    def test_rule_rejection_without_a_lease_clears_retry_memory(self):
        from sim.settlement import Decisions
        g = game()
        tc = g.frame(1).view.own[0]
        # Inject a bad proposal only. The actual kernel rejects the occupied site.
        original = Decisions.site

        def occupied(decisions, *args):
            if decisions.view.owner == 1:
                return tc.pos, set()
            return original(decisions, *args)

        with patch.object(Decisions, "site", occupied):
            row = step(g)
        build, = [r for r in row.replies if r.command.order.verb == "build"]
        self.assertEqual((build.command.source, build.reason, build.serial), ("rule", "rejected", None))
        self.assertNotIn(("house", tc.pos), g._governors[1].placements[1])
        retry = step(g)
        self.assertTrue(any(r.accepted and r.command.order.verb == "build" for r in retry.replies))

    def _loaded_wait(self):
        g = game()
        tc, *_, scout = g.frame(1).view.own
        step(g, lambda f: [
            f.claim("production", "pay", 80, Spec(tc.id, "train", item="villager")),
            f.claim("scouting", "move", 80, scout_order(scout))], ticks=2)
        g.save()
        g.reload()
        before = actor(g, scout.id)
        self.assertEqual((g.beat.tick, g.beat.generation), (2, 2))
        self.assertAlmostEqual(before.pos[0], 20.05, places=5)
        row = step(g, lambda f: [f.wait("production", tc.id, "save", 80),
                                 f.wait("scouting", scout.id, "keep", 80)], ticks=2)
        self.assertFalse(any(r.command.order.actor in (scout.id, tc.id) for r in row.replies))
        self.assertEqual(actor(g, scout.id).order, before.order)
        self.assertAlmostEqual(actor(g, scout.id).pos[0], 21.6, places=5)
        self.assertEqual(actor(g, tc.id).queue, ("villager",))
        self.assertEqual(g.frame(2).view.own[0].queue, ("villager",))
        return g, tc.id, scout, row

    def test_wait_after_load_keeps_motion_and_paid_villager_exactly_once(self):
        g, tc, scout, _ = self._loaded_wait()
        for _ in range(8):
            row = step(g, ticks=6)
            self.assertFalse(any(r.command.order.actor in (scout.id, tc) for r in row.replies))
        view = g.frame(1).view
        self.assertEqual((g.beat.tick, view.stock[0], actor(g, tc).queue), (52, 150, ()))
        self.assertEqual(sum(u.kind == "villager" for u in view.own), 4)
        self.assertEqual(sum(u.kind == "villager" for u in g.frame(2).view.own), 4)
        events = [e for e in g._session.referee_events() if e["actor"] == tc
                  and e["event"] in ("queued", "trained")]
        self.assertEqual([(e["event"], e["tick"]) for e in events], [("queued", 0), ("trained", 50)])
        self.assertEqual(events[0]["cost"], (50, 0, 0, 0))

    def test_only_explicit_interrupt_pauses_inherited_order_then_resume(self):
        g, tc, scout, row = self._loaded_wait()
        uid = scout.id
        pause = step(g, lambda f: [f.change(row.grants[uid], "interrupt_pause")], ticks=2)
        self.assertEqual((reply(pause, uid).command.order.verb, reply(pause, uid).serial),
                         ("guard", (2, 4)))
        pos = actor(g, uid).pos
        step(g, ticks=2)
        self.assertEqual(actor(g, uid).pos, pos)
        move = PlanCandidate("east", (scout_order(scout),))
        resume = step(g, lambda f: [f.change(pause.grants[uid], "resume", candidate=move)], ticks=2)
        self.assertEqual(reply(resume, uid).serial, (3, 8))
        self.assertGreater(actor(g, uid).pos[0], pos[0])
        self.assertEqual(actor(g, tc).queue, ("villager",))

    def test_wait_also_keeps_an_already_paid_foundation_in_progress(self):
        g = game()
        worker = g.frame(1).view.own[1].id
        spec = Spec(worker, "build", point=(16, 39), item="house")
        step(g, lambda f: [f.claim("construction", "house", 50, spec)], ticks=2)
        g.save()
        g.reload()
        order = actor(g, worker).order
        self.assertEqual(order.verb, "finish")
        hp = actor(g, order.target).hp
        row = step(g, lambda f: [f.wait("construction", worker, "keep", 60)], ticks=2)
        self.assertFalse(any(r.command.order.actor == worker for r in row.replies))
        self.assertEqual(actor(g, worker).order, order)
        self.assertGreater(actor(g, order.target).hp, hp)
        self.assertEqual(g.frame(1).view.stock[1], 175)

    def test_wait_timeout_or_release_has_no_authority_to_stop_prior_order(self):
        g, _, scout, row = self._loaded_wait()
        uid = scout.id
        before = actor(g, uid)
        fault = step(g, faults={1: [row.grants[uid]]})
        self.assertGreater(actor(g, uid).pos[0], before.pos[0])
        self.assertFalse(any(r.command.order.actor == uid for r in fault.replies))
        released = step(g, lambda f: [f.change(f.grants[uid], "revoke")])
        self.assertNotIn("stop-on-release", reasons(released))
        self.assertNotIn(uid, released.grants)
        self.assertEqual(reply(released, uid).command.source, "rule")

    def test_reserved_first_tc_leaves_second_available_then_immediate_handback(self):
        book = openings()
        book["start"].append(["town_center", 0, 8])
        g = game(book=book)
        a, b = [u.id for u in g.frame(1).view.own if u.kind == "town_center"]
        for i in range(5):
            choose = None if i else lambda f: [f.wait("production", a, "save", 24)]
            row = step(g, choose, ticks=2)
            self.assertEqual(g.frame(1).step.index, i + 1)
            self.assertEqual(g.frame(1).view.own[0].id, a)
            self.assertEqual((actor(g, a).queue, actor(g, b).queue, g.frame(1).view.stock[0]),
                             ((), ("villager",), 150))
            if not i:
                self.assertEqual((reply(row, b).command.source, reply(row, b).serial),
                                 ("rule", (1, 0)))
            else:
                self.assertIn("reserved", reasons(row))
        row = step(g, lambda f: [f.change(f.grants[a], "yield_to_base")], ticks=2)
        self.assertEqual((reply(row, a).command.source, reply(row, a).serial), ("rule", (1, 10)))
        self.assertEqual((actor(g, a).queue, actor(g, b).queue, g.frame(1).view.stock[0]),
                         (("villager",), ("villager",), 100))
        self.assertEqual([(e["actor"], e["tick"]) for e in g._session.referee_events()
                          if e["event"] == "queued" and e["actor"] in (a, b)], [(b, 0), (a, 10)])

    def test_blocked_house_does_not_poison_governor_retry_memory(self):
        g = game()
        worker = g.frame(1).view.own[1].id
        key = ("house", (12, 34))
        for i in range(3):
            choose = None if i else lambda f: [f.wait("construction", worker, "keep", 18)]
            row = step(g, choose, ticks=2)
            blocked, = [e.blocked for e in row.events if e.actor == worker and e.blocked]
            self.assertEqual((blocked.item, blocked.point), key)
            gov = g._governors[1]
            self.assertNotIn(key, gov.placements[1])
            self.assertNotIn(worker, gov.carriers)
            self.assertNotIn(worker, gov.attempts.leaving)
        row = step(g, lambda f: [f.change(f.grants[worker], "yield_to_base")], ticks=2)
        self.assertEqual(reply(row, worker).serial, (1, 6))
        self.assertEqual(g._governors[1].placements[1][key], 6)
        self.assertEqual(actor(g, worker).order.verb, "finish")

    def test_reverse_is_strict_mirrors_once_and_replays_both_directions(self):
        for bad in (None, 0, 1, "false"):
            with self.assertRaisesRegex(ValueError, "bad-reverse"):
                WholeGame(CONFIG, seed=17, reverse=bad)
        for reverse, x in ((False, 16), (True, 52)):
            g = WholeGame(CONFIG, seed=17, reverse=reverse)
            baseline = Runner(CONFIG, {k: dict(kind="base") for k in (1, 2)},
                              seed=17, family="public", salt="whole", reverse=reverse)
            self.assertIs(g._session._spec["reverse"], reverse)
            self.assertEqual(g.frame(1).view.own[0].pos, (x, 34))
            self.assertEqual(g.frame(2).view.own[0].pos, (68 - x, 34))
            for ticks in (1, 2, 3):
                baseline.step(ticks=ticks)
                step(g, ticks=ticks)
                self.assertEqual(g._session.checksum, baseline.session.checksum)
            g.save()
            g.reload()
            self.assertIs(g._session._spec["reverse"], reverse)
            self.assertEqual((g.beat.tick, g.frame(1).step.index), (6, 3))
            self.assertEqual(g._session.checksum, baseline.session.checksum)

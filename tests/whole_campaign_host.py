"""Exercise actual WHOLE-01 arbitration on prescribed observations and receipts.

No World or match is constructed. The tape has no economy, movement or combat
model. It only supplies prewritten views and fake acknowledgements for orders.
"""
from dataclasses import replace
from types import SimpleNamespace as Box
from unittest import TestCase

from sim import Order, Rules
from sim.model import Contact, with_commands
from sim.session.orders import executed
from whole_game.host import WholeGame

from opening_policy.bridge import Campaign
from opening_policy.campaign import CampaignPolicy
from opening_policy.field import Terrain
from opening_policy.menu import STOP
from tests.test_campaign_policy import CONTROL
from tests.test_opening_policy import CELLS, fixture, unit


class ReceiptTape:
    interval_ticks = 2
    hz = 10
    done = False

    def __init__(self, frames):
        self.rows, self.calls, self.tick = frames, [], 0
        self.index = 0
        self.reject = set()
        self.active = self.seats = self.manual = self.required = tuple(sorted(frames))
        self.latest = {s: Box(view=with_commands(rows[0], ()), receipts=())
                       for s, rows in frames.items()}

    def observe(self, seat):
        return self.latest[seat].view

    def frame(self, seat):
        return self.latest[seat]

    def receipts(self, seat):
        return self.latest[seat].receipts

    def step(self, batches, *, ticks):
        self.calls.append(batches)
        self.index += 1
        for s, orders in batches.items():
            view = self.rows[s][self.index]
            if view.tick != self.tick + ticks:
                raise AssertionError("incorrect fixture time")
            prior = {a: (count, last) for a, count, last in self.observe(s).commands}
            receipts = []
            for o in orders:
                if (self.tick, s, o.actor) in self.reject:
                    receipts.append(executed(o.actor, o.verb, False, "fixture-rejected", None))
                    continue
                serial = (prior.get(o.actor, (0,))[0] + 1, self.tick)
                prior[o.actor] = serial
                receipts.append(executed(o.actor, o.verb, True, "", serial))
            carry = tuple((u.id, *prior[u.id]) for u in view.own if u.id in prior)
            self.latest[s] = Box(view=with_commands(view, carry), orders=orders,
                                 receipts=tuple(receipts))
        self.tick += ticks
        return Box(tick=self.tick)


class Proposer:
    carriers = frozenset()
    attempts = None
    retry_s = 0

    def __init__(self, rules, proposals):
        self.rules, self.proposals = rules, proposals
        self.offered = []

    def __call__(self, view):
        self.offered.append(view.stock)
        # Intentionally ignore the reduced stock to test the second guard.
        return self.proposals.get(view.tick, ())


def observations(*rows, seat=1):
    return tuple(fixture(tick=2*i, owner=seat, **r).view for i, r in enumerate(rows))


def chooser(script):
    def score(q):
        plan = script.get(q.step.state.tick, ())
        index = len(q.step.prefix)
        if index >= len(plan):
            selected = STOP
        else:
            actor, verb, item, *group = plan[index]
            members = group[0] if group else ()
            options = [a for a in q.step.legal
                       if (a.actor, a.verb, a.item, a.members) == (actor, verb, item, members)]
            if not options:
                raise AssertionError(("unavailable choice", plan[index], q.step.legal))
            selected = options[0]
        selected = getattr(selected, q.field)
        return [100. if o == selected else -100. for o in q.options]
    return score


def campaign(views, plans, *, fallback=None, ttl=20, save_ticks=10, exclusive=()):
    # Bind only the reviewed host methods. Never invoke WholeGame.__init__.
    g = object.__new__(WholeGame)
    g._session = ReceiptTape(views)
    g._modes = {k: CONTROL.copy() for k in plans}
    g._match_id, g._busy, g._failed = "fixture", False, False
    rules = Rules.load()
    g._governors = {k: Proposer(rules, (fallback or {}).get(k, {})) for k in views}
    g._reset(1)
    players = {k: CampaignPolicy(rules, match="fixture", seat=k, generation=1, seed=24,
                                version="offline-stub", ttl=ttl, save_ticks=save_ticks,
                                score=chooser(plan), critic=lambda step: 0., greedy=True,
                                exclusive=exclusive)
               for k, plan in plans.items()}
    return Campaign(g, players)


def run(driver, **options):
    return driver.step(driver.game.beat, **options)


def verbs(rows):
    return [(r.command.source, r.command.order.actor, r.command.order.verb) for r in rows.replies]


class JointTests(TestCase):
    def test_save_survives_multiple_beats_then_upgrade_commits_once(self):
        frames = observations(*[dict(stock=(n, 200, 50, 0)) for n in (450, 490, 550, 0, 0)])
        base = (Order(1, "train", item="villager"), Order(2, "train", item="villager"))
        plans = {0: [(1, "reserve", "feudal")], 4: [(1, "research", "feudal")]}
        d = campaign({1: frames}, {1: plans}, fallback={1: {0: base, 2: base, 4: base}})
        rows, result = run(d)
        self.assertEqual(result[1].outcomes[0].status, "reserved")
        self.assertEqual(verbs(rows[1]), [])
        rows, result = run(d)
        self.assertEqual(result[1].saving.expires, 10)
        self.assertEqual(verbs(rows[1]), [])
        rows, result = run(d)
        self.assertIsNone(result[1].saving)
        self.assertEqual(result[1].release_reason, "submitted")
        self.assertEqual(verbs(rows[1]), [("policy", 1, "research"), ("rule", 2, "train")])
        self.assertEqual(result[1].outcomes[0].payment, "unknown")
        rows, _ = run(d)
        self.assertEqual(verbs(rows[1]), [])
        self.assertEqual([s[0] for s in d.game._governors[1].offered], [0, 0, 50, 0])
        self.assertEqual(len(d.game._session.calls), 4)

    def test_interrupted_gather_is_resumed_and_released_with_new_capability(self):
        own = fixture().view.own
        harvesting = tuple(replace(u, order=Order(5, "gather", -1)) if u.id == 5 else u for u in own)
        rows = observations({}, {"own": harvesting}, {}, {"own": harvesting}, {"own": harvesting}, {})
        plan = {0: [(5, "gather", "")], 2: [(5, "interrupt_pause", "")],
                4: [(5, "resume", "")], 6: [(5, "continue_current", "")],
                8: [(5, "yield_to_base", "")]}
        d = campaign({1: rows}, {1: plan}, fallback={1: {8: (Order(5, "idle"),)}})
        output, seqs = [], []
        for _ in range(5):
            records, result = run(d)
            output.append((result[1].outcomes[0].status, verbs(records[1])))
            if 5 in records[1].grants:
                seqs.append(records[1].grants[5].lease.grant_seq)
        self.assertEqual(output, [("accepted", [("policy", 5, "gather")]),
                                  ("paused", [("policy", 5, "idle")]),
                                  ("resumed", [("policy", 5, "gather")]),
                                  ("continued", []), ("released", [("rule", 5, "idle")])])
        self.assertTrue(seqs[0] < seqs[1] < seqs[2] == seqs[3])
        self.assertFalse(records[1].grants)

    def test_build_interrupt_can_only_finish_the_same_confirmed_foundation(self):
        own = fixture().view.own
        site = unit(7, "house", (13., 9.), finished=False)
        working = tuple(replace(u, order=Order(5, "finish", 7)) if u.id == 5 else u for u in own)
        frames = observations({}, {"own": (*working, site)}, {"own": (*own, site)}, {})
        d = campaign({1: frames}, {1: {0: [(5, "build", "house")],
                     2: [(5, "interrupt_pause", "")], 4: [(5, "resume", "")]}})
        first, _ = run(d, terrain={1: Terrain(CELLS)})
        self.assertEqual(first[1].replies[0].command.order.point, site.pos)
        run(d)
        last, result = run(d)
        self.assertEqual(last[1].replies[0].command.order, Order(5, "finish", 7))
        self.assertEqual(result[1].outcomes[0].payment, "free")
        issued = [o.verb for orders in d.game._session.calls for o in orders[1]]
        self.assertEqual(issued, ["build", "idle", "finish"])

    def test_depleted_target_is_not_resumable_even_if_same_handle_returns(self):
        own = fixture().view.own
        busy = tuple(replace(u, order=Order(5, "gather", -1)) if u.id == 5 else u for u in own)
        frames = observations({}, {"own": busy}, {"resources": ()}, {}, {})
        d = campaign({1: frames}, {1: {0: [(5, "gather", "")], 2: [(5, "interrupt_pause", "")]}})
        run(d)
        run(d)
        for _ in range(2):
            _, result = run(d)
            self.assertNotIn("resume", [a.verb for a in result[1].trace.opening.catalog])

    def test_scout_route_rechecks_threat_before_resume(self):
        scout = unit(7, "scout", (17.5, 9.5))
        ground = Terrain(explore=((27.5, 9.5),))
        moving = replace(scout, order=Order(7, "move", point=ground.explore[0]))
        threat = Contact(-45, 2, "archer", (22.5, 10.), 25, 4, True)
        own = fixture().view.own
        still = {"own": (*own, scout)}
        frames = observations(still, {"own": (*own, moving)},
                              dict(still, visible=(threat,)), still, still)
        script = {0: [(7, "move", "")], 2: [(7, "interrupt_pause", "")], 6: [(7, "resume", "")]}
        d = campaign({1: frames}, {1: script})
        first, _ = run(d, terrain={1: ground})
        paused, _ = run(d, terrain={1: ground})
        _, exposed = run(d, terrain={1: ground})
        resumed, _ = run(d, terrain={1: ground})
        self.assertEqual(verbs(paused[1]), [("policy", 7, "guard")])
        self.assertNotIn("resume", [a.verb for a in exposed[1].trace.opening.catalog])
        self.assertEqual(first[1].replies[0].command.order, resumed[1].replies[0].command.order)

    def test_two_seats_same_actor_ids_isolated_and_one_barrier(self):
        economy = {"stock": (450, 200, 50, 0)}
        views = {i: observations(economy, economy, seat=i) for i in (1, 2)}
        base = (Order(2, "train", item="villager"),)
        d = campaign(views, {1: {0: [(1, "reserve", "feudal")]}, 2: {}},
                     fallback={1: {0: base}, 2: {0: base}})
        rows, results = run(d)
        self.assertEqual(verbs(rows[1]), [])
        self.assertEqual(verbs(rows[2]), [("rule", 2, "train")])
        self.assertIsNone(results[2].saving)
        self.assertEqual(len(d.game._session.calls), 1)
        self.assertEqual(tuple(d.game._session.calls[0]), (1, 2))
        self.assertTrue(all(type(g) is Proposer for g in d.game._governors.values()))

    def test_expiry_yields_no_reclaim_on_the_closing_barrier(self):
        d = campaign({1: observations({}, {}, {}, {})}, {1: {0: [(1, "wait", "")]}}, ttl=2)
        run(d)
        _, expired = run(d)
        _, next_beat = run(d)
        self.assertNotIn(1, [a.actor for a in expired[1].trace.opening.catalog])
        self.assertIn(1, [a.actor for a in next_beat[1].trace.opening.catalog])

    def test_stale_generation_rejected_before_submission(self):
        d = campaign({1: observations({}, {})}, {1: {}})
        d.game._reset(2)
        with self.assertRaisesRegex(ValueError, "foreign"):
            run(d)
        self.assertFalse(d.game._session.calls)

    def test_renew_does_not_reissue_an_order_or_spend_again(self):
        rows = observations({}, {}, {}, {})
        script = {0: [(1, "train", "villager")], 2: [(1, "renew", "")]}
        d = campaign({1: rows}, {1: script}, ttl=4)
        old, _ = run(d)
        new, result = run(d)
        self.assertEqual(result[1].outcomes[0].status, "renewed")
        self.assertEqual((old[1].grants[1].expires, new[1].grants[1].expires), (4, 6))
        self.assertEqual(verbs(new[1]), [])
        self.assertEqual(d.game._session.calls[-1][1], ())

    def test_authority_timeout_does_not_enable_a_stale_resume(self):
        scout = unit(7, "scout", (17.5, 9.5))
        ground = Terrain(explore=((27.5, 9.5),))
        own = (*fixture().view.own, scout)
        d = campaign({1: observations(*[{"own": own}] * 4)}, {1: {0: [(7, "move", "")]}})
        rows, _ = run(d, terrain={1: ground})
        _, fallback = run(d, terrain={1: ground}, faults={1: (rows[1].grants[7],)})
        _, rotated = run(d, terrain={1: ground})
        for result in (fallback, rotated):
            self.assertNotIn(7, [a.actor for a in result[1].trace.opening.catalog])

    def test_actual_governor_two_hidden_starts_same_approved_orders_and_free_tc(self):
        from sim.match import openings
        from sim.settlement import Governor
        scout = unit(7, "scout", (28., 24.))
        state = dict(own=(*fixture().view.own, scout), stock=(100, 0, 0, 0))
        unrestricted, restricted = [], []
        for opponent in ((29., 30.), (43., 42.)):
            frames = observations(state, state)
            d = campaign({1: frames}, {1: {0: [(1, "wait", "")]}})
            args = (["." * 60] * 60, d.players[1].rules, openings(), "balanced",
                    (10., 10.), [opponent], 200)
            raw = Governor(*args)(frames[0])
            unrestricted.append(next(o.point for o in raw if o.verb == "assault"))
            self.assertIn(Order(1, "train", item="villager"), raw)
            d.game._governors[1] = Governor(*args)
            rows, results = run(d)
            approved = tuple(r.command.order for r in rows[1].replies)
            restricted.append((results[1].trace, approved))
            self.assertIn(Order(2, "train", item="villager"), approved)
            self.assertNotIn(Order(1, "train", item="villager"), approved)
            self.assertNotIn("assault", [o.verb for o in approved])
        self.assertNotEqual(*unrestricted)
        self.assertEqual(*restricted)

    def test_early_failure_restores_wrappers_and_never_resubmits(self):
        d = campaign({1: observations({}, {})}, {1: {}})
        d.players[1].critic = lambda step: float("nan")
        with self.assertRaisesRegex(ValueError, "critic"):
            run(d)
        self.assertIs(type(d.game._governors[1]), Proposer)
        self.assertFalse(d.game._session.calls)
        with self.assertRaisesRegex(ValueError, "invalidated"):
            run(d)

    def test_after_barrier_failure_is_not_retried_or_charged_twice(self):
        d = campaign({1: observations({}, {}, {})}, {1: {0: [(1, "train", "villager")]}})

        def broken_export(beat):
            raise RuntimeError("missing export")

        with self.assertRaisesRegex(RuntimeError, "missing export"):
            run(d, evidence=broken_export)
        self.assertEqual(len(d.game._session.calls), 1)
        self.assertIs(type(d.game._governors[1]), Proposer)
        with self.assertRaisesRegex(ValueError, "invalidated"):
            run(d)
        self.assertEqual(len(d.game._session.calls), 1)

    def test_small_actor_to_commands_to_seven_wake_joint_replay(self):
        from opening_policy.credit import CLOCK, review
        from opening_policy.network import ActorCritic
        from opening_policy.objective import objective
        frames = observations(*[{}] * 8)
        d = campaign({1: frames}, {1: {}})
        actor = ActorCritic.initial(seed=42, width=8)
        d.players[1] = actor.controller(d.players[1].rules, match="fixture", generation=1,
                                        seat=1, seed=24, ttl=12, save_ticks=20)
        result = [run(d, terrain={1: Terrain(CELLS)})[1][1] for _ in range(7)]
        self.assertEqual([len(r.trace.opening.state.history) for r in result], [0, 1, 2, 3, 4, 4, 4])
        self.assertEqual({r.wake.policy for r in result}, {actor.version})
        self.assertEqual(len(d.game._session.calls), 7)
        self.assertTrue(any(d.game._session.calls[i][1] for i in range(7)))
        # Hypothetical terminal label only. The tape has no win condition.
        probe = review([r.wake for r in result], target="draw", stop_tick=14, schedule=CLOCK)
        for row, r in zip(probe.rows, result, strict=True):
            estimated = objective(actor, actor, r.trace, advantage=row.advantage,
                                  value_target=row.value_target)
            self.assertEqual(estimated.ratio, 1.)
            self.assertEqual(estimated.value, r.wake.critic)

    def test_optional_advice_never_changes_submissions_or_training_record(self):
        from threading import Event
        from live_probe.advisor import Advisor
        from live_probe.protocol import Session
        from tests.test_live_advisor import ALT, finish

        state = dict(age=2, stock=(120, 160, 90, 20), own=(unit(71, "range"), unit(72, "range")))
        frames = observations(state, state)
        plan = {0: [(71, "train", "archer"), (72, "train", "archer")]}

        def probe(ask=None, *, slow=False):
            d = campaign({1: frames}, {1: plan})
            p = d.players[1]
            p.greedy = False
            sample = p._sample
            reports = []

            def observed(menu):
                trace, wake = sample(menu)
                if ask is not None:
                    binding = dict(index=1, version=1, tick=0, hz=10, wall_ns=5)
                    sent = a.poll_trace(trace, request=True, **binding)
                    self.assertEqual(sent.reason, "sent")
                    if not slow:
                        finish(self, a)  # deterministic test timing only
                    reports.append(a.poll_trace(trace, **binding))
                return trace, wake

            if ask is not None:
                a = Advisor(Session(1234567, 1), ask, match="fixture")
            p._sample = observed
            records, results = run(d)
            self.assertIsNotNone(results[1].wake)
            self.assertEqual(verbs(records[1]), [("policy", 71, "train"), ("policy", 72, "train")])
            self.assertEqual([o.item for o in d.game._session.calls[0][1]], ["archer", "archer"])
            if slow:
                release.set()
                finish(self, a)
                self.assertEqual(a.poll(None, game_s=1, wall_ns=6).reason, "menu_changed")
            return (d.game._session.calls, results[1]), reports

        def disconnect(_):
            raise ConnectionError("private")

        release = Event()
        self.addCleanup(release.set)
        baseline, _ = probe()
        for ask, status in ((lambda _: ALT, "different"), (lambda _: "43", "invalid"),
                            (disconnect, "unavailable"), (lambda _: release.wait(5) and ALT, "pending")):
            outcome, reports = probe(ask, slow=status == "pending")
            self.assertEqual(outcome, baseline)
            self.assertEqual([(r.reason, r.local_id, r.proposed_id) for r in reports],
                             [(status, 1, 2 if status == "different" else None)])

    def test_formation_receipts_are_per_unit_credit_is_per_wake(self):
        from opening_policy.batch import Episode, inspect_batch
        from opening_policy.credit import CLOCK
        from tests.test_campaign_squads import formation_actor, troops
        rows = observations({"own": troops()}, {"own": troops()})
        base = tuple(Order(i, "guard") for i in range(7, 11))
        d = campaign({1: rows}, {1: {}}, fallback={1: {0: base}})
        actor = formation_actor()
        d.players[1] = actor.controller(d.players[1].rules, match="fixture", generation=1,
                                        seat=1, seed=24, ttl=12, save_ticks=20)
        d.game._session.reject.add((0, 1, 8))
        records, results = run(d)
        result, record = results[1], records[1]
        self.assertEqual([a.actors for a in result.trace.actions], [(7, 8, 9, 10)])
        group, = result.by_intent()
        self.assertEqual([(r.action.actor, r.status) for r in group],
                         [(7, "accepted"), (8, "rejected"), (9, "accepted"), (10, "accepted")])
        self.assertEqual({g.goal for g in record.grants.values()}, {"opening/0/0/guard"})
        self.assertEqual(len({g.lease.lease_id for g in record.grants.values()}), 4)
        self.assertEqual(len({r.command.decision for r in record.replies}), 4)
        self.assertEqual(len(d.game._session.calls), 1)
        self.assertEqual(result.rule_blocks, tuple((i, "reserved-actor") for i in range(7, 11)))

        def review(decision):
            # Synthetic label only. There is no physical outcome on this tape.
            ep = Episode("A", "train", "win", 2, (decision,))
            return inspect_batch(actor, actor, [ep], roster={"fixture": "A"},
                                 held_out={"B"}, schedule=CLOCK)

        summary = review(result)
        self.assertEqual((summary.matches, summary.wakes, summary.choices), (1, 1, 1))
        for damaged in (group[:1] + group[2:], tuple(reversed(group)), group + group[:1]):
            bad = replace(result, outcomes=damaged)
            with self.assertRaisesRegex(ValueError, "member"):
                bad.by_intent()
            with self.assertRaisesRegex(ValueError, "action evidence"):
                review(bad)

    def test_squad_recovers_only_accepted_members_after_partial_rejection(self):
        from tests.test_campaign_squads import troops
        team = troops()
        point = (27., 17.)
        ground = Terrain(explore=(point,))
        moving = tuple(replace(u, order=Order(u.id, "move", point=point))
                       if u.id != 8 else u for u in team)
        paused = tuple(replace(u, order=Order(u.id, "guard")) if u.id != 8 else u for u in team)
        frames = observations({"own": team}, {"own": moving}, {"own": paused}, {"own": moving})
        plan = {0: [(7, "move", "", (8, 9, 10))], 2: [(7, "interrupt_pause", "", (9, 10))],
                4: [(7, "resume", "", (9, 10))]}
        d = campaign({1: frames}, {1: plan})
        d.game._session.reject.add((0, 1, 8))
        batches = []
        for _ in range(3):
            records, outcomes = run(d, terrain={1: ground})
            group, = outcomes[1].by_intent()
            batches.append([(x.action.actor, x.status) for x in group])
        self.assertEqual(batches[0], [(7, "accepted"), (8, "rejected"), (9, "accepted"), (10, "accepted")])
        self.assertEqual(batches[1:], [[(i, status) for i in (7, 9, 10)] for status in ("paused", "resumed")])
        self.assertEqual([[o.actor for o in c[1]] for c in d.game._session.calls],
                         [[7, 8, 9, 10], [7, 9, 10], [7, 9, 10]])
        self.assertEqual([o.verb for o in d.game._session.calls[1][1]], ["guard"] * 3)
        self.assertTrue(all(o.point == point for o in d.game._session.calls[2][1]))

    def test_two_teams_same_order_keep_distinct_goals_when_mixed(self):
        from tests.test_campaign_squads import troops
        own = troops()
        moved = tuple(replace(u, pos=(9.+i, 18.)) for u, i in zip(own, (1, 3, 0, 2)))
        frames = observations({"own": own}, {"own": moved}, {"own": moved})
        plan = {0: [(7, "guard", "", (8,)), (9, "guard", "", (10,))]}
        d = campaign({1: frames}, {1: plan})
        records, outcomes = run(d)
        self.assertEqual(len({g.goal for g in records[1].grants.values()}), 2)
        self.assertEqual([len(group) for group in outcomes[1].by_intent()], [2, 2])
        _, results = run(d)
        grouped = {frozenset(a.actors) for a in results[1].trace.opening.catalog
                   if a.members and a.verb == "yield_to_base"}
        self.assertEqual(grouped, {frozenset((7, 8)), frozenset((9, 10))})

    def test_actual_governor_stop_cannot_make_unselected_decisions_in_direct_mode(self):
        from sim.match import openings
        from sim.settlement import Governor
        from opening_policy.treasury import DIRECT
        state = dict(stock=(100, 0, 0, 0))
        for scope, expected in (((), [(5, "gather"), (6, "gather"), (1, "train")]),
                                (("production",), [(5, "gather"), (6, "gather")]), (DIRECT, [])):
            d = campaign({1: observations(state, state)}, {1: {}}, exclusive=scope)
            d.game._governors[1] = Governor(["."*60]*60, d.players[1].rules, openings(),
                                             "balanced", (10., 10.), [(29., 30.)], 200)
            records, results = run(d)
            result = results[1]
            self.assertFalse(result.trace.actions)
            self.assertEqual(result.trace.opening.state.exclusive, scope)
            self.assertEqual(verbs(records[1]), [("rule", a, v) for a, v in expected])
            self.assertEqual([(e.actor, e.verb) for e in result.executions], expected)
            self.assertTrue(all(e.accepted and not e.delegated for e in result.executions))
            self.assertEqual(len(result.rule_blocks), 3-len(expected))

    def test_full_control_allows_the_selected_orders_and_no_extras(self):
        from opening_policy.treasury import DIRECT
        frames = observations({}, {})
        fallback = (Order(1, "train", item="villager"), Order(2, "train", item="villager"),
                    Order(5, "gather", -1), Order(6, "gather", -1))
        plan = {0: [(2, "train", "villager"), (5, "gather", "")]}
        d = campaign({1: frames}, {1: plan}, fallback={1: {0: fallback}}, exclusive=DIRECT)
        records, results = run(d)
        self.assertEqual(verbs(records[1]), [("policy", 2, "train"), ("policy", 5, "gather")])
        self.assertEqual([(e.domain, e.source) for e in results[1].executions],
                         [("production", "policy"), ("economy", "policy")])
        self.assertEqual(len(results[1].rule_blocks), 4)

    def test_release_is_per_actor_per_domain_and_single_beat(self):
        from opening_policy.treasury import DIRECT
        for first in (Order(1, "research", item="feudal"), Order(1, "train", item="villager")):
            other = Order(2, "train", item="villager")
            plan = {0: [(1, "wait", "")], 2: [(1, "yield_to_base", "")]}
            proposals = {2: (first, other), 4: (Order(1, "train", item="villager"),)}
            d = campaign({1: observations({}, {}, {}, {})}, {1: plan},
                         fallback={1: proposals}, exclusive=DIRECT)
            run(d)
            records, results = run(d)
            expected = [("rule", 1, "train")] if first.verb == "train" else []
            self.assertEqual(verbs(records[1]), expected)
            self.assertTrue(all(e.delegated for e in results[1].executions))
            self.assertIn((2, "policy-production"), results[1].rule_blocks)
            records, results = run(d)
            self.assertFalse(records[1].replies)
            self.assertEqual(results[1].rule_blocks, ((1, "policy-production"),))

    def test_not_claiming_a_host_domain_cannot_silently_enable_exclusive(self):
        d = campaign({1: observations({}, {})}, {1: {}}, exclusive=("production",))
        d.game._states[1].modes["production"] = "rule"
        with self.assertRaisesRegex(ValueError, "domain unavailable"):
            run(d)
        self.assertFalse(d.game._session.calls)

    def test_batch_does_not_mix_direct_and_implicit_rule_assistance(self):
        from opening_policy.batch import Episode, inspect_batch
        from opening_policy.credit import CLOCK
        from opening_policy.treasury import DIRECT
        from tests.test_campaign_squads import formation_actor, troops
        frames = observations({"own": troops()}, {"own": troops()})
        d = campaign({1: frames}, {1: {}})
        a = formation_actor()
        d.players[1] = a.controller(d.players[1].rules, match="fixture", generation=1,
                                    seat=1, seed=24, ttl=12, save_ticks=20, exclusive=DIRECT)
        _, result = run(d)
        ep = Episode("A", "train", "draw", 2, (result[1],))
        args = dict(roster={"fixture": "A"}, held_out={"B"}, schedule=CLOCK)
        with self.assertRaisesRegex(ValueError, "contract"):
            inspect_batch(a, a, [ep], **args)
        self.assertEqual(inspect_batch(a, a, [ep], exclusive=DIRECT, **args).wakes, 1)

    def test_recurrent_memory_is_per_seat_and_only_advances_after_settlement(self):
        from opening_policy.memory import Recurrent
        from opening_policy.network import ActorCritic
        from opening_policy.treasury import DIRECT
        model = Recurrent.attach(ActorCritic.initial(seed=14, width=5), seed=43)

        def collect(other_food):
            self_rows = observations(*([{}] * 9))
            opponent_rows = observations(*([{"stock": (other_food, 200, 50, 0)}] * 9), seat=2)
            d = campaign({1: self_rows, 2: opponent_rows}, {1: {}, 2: {}})
            for s in (1, 2):
                d.players[s] = model.controller(d.players[s].rules, match="fixture", generation=1,
                                                seat=s, seed=24, ttl=12, save_ticks=20,
                                                exclusive=DIRECT)
            from whole_game.protocol import SeatFrame
            for s in (1, 2):
                p = d.players[s]
                f = SeatFrame(d.game.beat, d.game.frame(s).view, CONTROL.copy(), {}, ())
                self.assertEqual(p.preview(f), p.preview(f))
                self.assertEqual(tuple(p._frame.memory), (0.,)*5)
            results = [run(d)[1] for _ in range(8)]
            self.assertEqual(len(d.game._session.calls), 8)
            for s in (1, 2):
                h = model.zero()
                for pair in results:
                    r = pair[s]
                    self.assertEqual(tuple(h), r.memory)
                    self.assertEqual(r.wake.critic, model.bind(h).critic(r.trace.opening.step()))
                    h, _ = model.advance(h, r.trace)
                    self.assertEqual(tuple(h), r.memory_after)
            self.assertNotEqual(results[-1][1].memory, results[-1][2].memory)
            self.assertTrue(any(len(pair[1].trace.actions) > 1 for pair in results))
            return results

        a, b = collect(300), collect(900)
        self.assertEqual([r[1] for r in a], [r[1] for r in b])
        self.assertNotEqual(a[-1][2].memory, b[-1][2].memory)

    def test_host_record_round_trip_rechecks_formation_and_mixed_acceptance(self):
        from tempfile import TemporaryDirectory
        from opening_policy.archive import Registration, publish, restore
        from opening_policy.batch import Episode
        from opening_policy.comparison import Conditions, Fixture
        from opening_policy.features import VERSION
        from opening_policy.treasury import DIRECT
        from tests.test_campaign_squads import formation_actor, troops
        frames = observations({"own": troops()}, {"own": troops()})
        d = campaign({1: frames}, {1: {}})
        a = formation_actor()
        d.players[1] = a.controller(d.players[1].rules, match="fixture", generation=1, seat=1,
                                    seed=24, ttl=12, save_ticks=20, exclusive=DIRECT)
        d.game._session.reject.add((0, 1, 8))
        _, results = run(d)
        ep = Episode("A", "train", "unresolved", 2, (results[1],))
        conditions = Conditions("fixture", "rules", "book", "base", "direct", VERSION,
                                "sample", 2, 1)
        reg = Registration("test-only", "fixture", Fixture("A", "map", "fixed", False, 24),
                           conditions, a.version, 1, DIRECT)
        with TemporaryDirectory() as folder:
            seal = publish(folder, reg, a, ep)
            loaded = restore(folder, reg, a, expected=seal)
        self.assertEqual(ep, loaded)
        group, = loaded.decisions[0].by_intent()
        self.assertEqual([(m.action.actor, m.status) for m in group if m.status != "accepted"],
                         [(8, "rejected")])

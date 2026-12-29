"""Local fake callables only. No network, games, model or game file writes."""
from dataclasses import asdict, replace
import json
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import patch

from live_probe.advisor import Advisor, Report, range_menu
from live_probe.protocol import Session
from tests.test_live_shadow import MENU, ALT
from tests.test_opening_policy import Rules, fixture, unit

if Rules is not None:
    from opening_policy.choice import choose, replay
    from opening_policy.menu import Opening

SESSION = Session(1234567, 1)
SAME = '{"choice_id":1}'


def advisor(ask, session=SESSION, **limits):
    return Advisor(session, ask, match="test", **limits)


def poll(a, menu=MENU, *, game_s=5, wall_ns=7, request=False):
    return a.poll(menu, game_s=game_s, wall_ns=wall_ns, request=request)


def finish(test, a):
    # Only the tests ever wait for a worker. Never needed by the play loop.
    a._worker.join(3)
    test.assertFalse(a._worker.is_alive())


class Nonblocking(TestCase):
    def blocked(self):
        started, release, calls = Event(), Event(), []

        def slow(payload):
            calls.append(payload)
            if len(calls) == 1:
                started.set()
                if not release.wait(5):
                    return None
                return ALT
            return SAME

        a = advisor(slow)
        self.addCleanup(release.set)
        sent = poll(a, request=True)
        self.assertEqual(sent.reason, "sent")
        self.assertTrue(started.wait(3))
        self.assertTrue(a._worker.daemon)
        return a, sent, release, calls

    def test_pending_and_timeout_do_not_wait_or_stack_calls(self):
        a, sent, release, calls = self.blocked()
        for _ in range(100):
            self.assertEqual(poll(a, request=True).reason, "pending")
        self.assertEqual(calls, [MENU.payload()])
        due = poll(a, wall_ns=10**10 + 7, request=True)
        self.assertEqual((due.reason, due.digest, due.elapsed_wall_ns),
                         ("timeout", sent.digest, 10**10))
        for _ in range(100):
            self.assertEqual(poll(a, wall_ns=10**10 + 7, request=True), Report("busy", 1))
        self.assertEqual(len(calls), 1)
        release.set()
        finish(self, a)
        newer = poll(a, wall_ns=10**10 + 8, request=True)
        self.assertEqual((newer.reason, newer.sequence), ("sent", 2))
        self.assertNotEqual(sent.digest, newer.digest)
        finish(self, a)
        done = poll(a, wall_ns=10**10 + 9)
        self.assertEqual((done.reason, done.proposed_id, done.digest), ("same", 1, newer.digest))
        self.assertEqual(poll(a, wall_ns=10**10 + 10), Report("idle", 1))

    def test_changed_or_missing_menu_revokes_before_return(self):
        for menu in (None, replace(MENU, version=4), replace(MENU, default_id=2),
                     replace(MENU, choices=(2,), default_id=2)):
            a, sent, release, calls = self.blocked()
            drop = poll(a, menu, game_s=6, request=True)
            self.assertEqual((drop.reason, drop.local_id, drop.proposed_id, drop.digest),
                             ("menu_changed", menu.default_id if menu else None, None, sent.digest))
            release.set()
            finish(self, a)
            self.assertEqual(poll(a, game_s=6), Report("idle", 1))
            self.assertEqual(len(calls), 1)

    def test_game_clock_deadline_wins_even_if_reply_queued(self):
        a = advisor(lambda _: ALT)
        sent = poll(a, request=True)
        finish(self, a)
        done = poll(a, game_s=35, wall_ns=8)
        self.assertEqual((done.reason, done.elapsed_game_s, done.elapsed_wall_ns, done.digest),
                         ("timeout", 30, 1, sent.digest))
        self.assertIsNone(done.proposed_id)

    def test_reload_discards_old_result_without_unbounded_workers(self):
        a, sent, release, calls = self.blocked()
        a.reload(2)
        self.assertEqual(poll(a, game_s=0, wall_ns=0, request=True), Report("busy", 1))
        release.set()
        finish(self, a)
        fresh = poll(a, request=True)
        self.assertNotEqual(sent.digest, fresh.digest)
        self.assertEqual(fresh.generation, 2)
        finish(self, a)
        self.assertEqual(poll(a).reason, "same")
        self.assertEqual(len(calls), 2)

    def test_clock_rollback_discards_reply(self):
        a = advisor(lambda _: ALT)
        poll(a, request=True)
        finish(self, a)
        with self.assertRaisesRegex(ValueError, "backwards"):
            poll(a, game_s=4)
        self.assertEqual(poll(a), Report("idle", 1))

    def test_unavailable_bad_reply_and_failures_are_redacted(self):
        def disconnected(_):
            raise ConnectionError("PRIVATE")

        for ask, expected in ((disconnected, "unavailable"), (lambda _: None, "unavailable"),
                              (lambda _: "PRIVATE", "invalid"), (lambda _: ALT * 1000, "invalid"),
                              (lambda _: ALT.encode(), "invalid"), (lambda _: "43", "invalid"),
                              (lambda _: '{"choice_id":2,"verb":"attack"}', "invalid"),
                              (lambda _: '{"choice_id":0}', "abstained")):
            a = advisor(ask)
            for _ in range(2):
                sent = poll(a, request=True)
                finish(self, a)
                done = poll(a)
                self.assertEqual((done.reason, done.local_id, done.proposed_id, done.digest),
                                 (expected, 1, None, sent.digest))
                self.assertNotIn("PRIVATE", json.dumps(asdict(done)))

    def test_worker_start_failure_recovers(self):
        a = advisor(lambda _: ALT)
        with patch("live_probe.advisor.Thread.start", side_effect=RuntimeError("PRIVATE")):
            self.assertEqual(poll(a, request=True).reason, "unavailable")
        self.assertEqual(poll(a, request=True).reason, "sent")
        finish(self, a)
        self.assertEqual(poll(a).reason, "different")

    def test_no_menu_no_call_and_no_automatic_resubmission(self):
        calls = []
        a = advisor(calls.append)
        for menu in (None, replace(MENU, choices=(1,)), replace(MENU, free_population=0)):
            self.assertEqual(poll(a, menu, request=True).reason, "no_alternative")
        self.assertEqual(a.poll(MENU, game_s=6).reason, "idle")
        self.assertFalse(calls)

    def test_local_binding_never_goes_to_model(self):
        digests, calls = set(), []
        for session, limits, menu in ((SESSION, {}, MENU), (Session(1234567, 2), {}, MENU),
                                      (Session(1234568, 1), {}, MENU), (SESSION, dict(game_ttl=5), MENU),
                                      (SESSION, {}, replace(MENU, producer=72)),
                                      (SESSION, {}, replace(MENU, version=4))):
            a = advisor(calls.append, session, **limits)
            sent = poll(a, menu, request=True)
            finish(self, a)
            digests.add(sent.digest)
        self.assertEqual(len(digests), 6)
        self.assertEqual(calls, [MENU.payload()] * 6)


@skipUnless(Rules is not None, "requires BOT's SIM submodule")
class PrefixProjection(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    @staticmethod
    def score(query):
        preferred = dict(domain="production", verb="train", actor=71, item="archer")
        return tuple(float(v == preferred.get(query.field)) for v in query.options)

    def trace(self, stock=(120, 160, 90, 20), **changes):
        settings = dict(age=2, stock=stock, own=(unit(71, "range"), unit(72, "range")))
        o = Opening.from_frame(fixture(**(settings | changes)), self.rules)
        return choose(o, self.score, seed=43, greedy=True)

    def check(self, a, trace, *, index=0, version=1, tick=0, request=True):
        return a.poll_trace(trace, index=index, version=version, tick=tick, hz=10,
                            wall_ns=4, request=request)

    def test_real_menu_prefix_and_local_trace_not_overwritten(self):
        calls = []
        trace = self.trace()
        self.assertEqual([(x.actor, x.item) for x in trace.actions], [(71, "archer"), (72, "archer")])
        a = advisor(lambda payload: calls.append(payload) or ALT)
        sent = self.check(a, trace, index=1)
        self.assertEqual(sent.reason, "sent")
        finish(self, a)
        expected = replace(MENU, producer=72, version=1, stock=(120, 135, 45, 20), free_population=7)
        self.assertEqual(calls, [expected.payload()])
        done = self.check(a, trace, index=1)
        self.assertEqual((done.reason, done.local_id, done.proposed_id), ("different", 1, 2))
        self.assertEqual(trace, replay(trace, trace.opening, self.score))
        self.assertEqual(trace, self.trace())

    def test_one_legal_choice_or_busy_producer(self):
        a = advisor(lambda _: ALT)
        trace = self.trace(stock=(120, 160, 45, 20))
        self.assertEqual(self.check(a, trace, index=1), Report("no_alternative", 2))
        valid = self.trace()
        self.assertEqual(self.check(a, valid).reason, "sent")
        finish(self, a)
        busy = self.trace(own=(unit(71, "range", queue=("archer",)),))
        self.assertFalse(busy.actions)
        done = self.check(a, busy)
        self.assertEqual((done.reason, done.local_id, done.proposed_id), ("menu_changed", None, None))

    def test_foreign_or_stale_inputs_invalidate_queued_response(self):
        trace = self.trace()
        for change in (dict(seat=2), dict(match="unrelated"), dict(generation=2), dict(tick=1)):
            a = advisor(lambda _: ALT)
            self.check(a, trace)
            finish(self, a)
            forged = replace(trace, opening=replace(trace.opening, **change))
            self.assertEqual(self.check(a, forged), Report("invalid_trace", None))
            self.assertEqual(self.check(a, trace, request=False), Report("idle", 1))
        a = advisor(lambda _: ALT)
        self.assertEqual(self.check(a, trace, tick=1).reason, "invalid_trace")
        tampered = replace(trace, actions=(replace(trace.actions[0], cost=(0, 0, 0, 0)),))
        self.assertEqual(self.check(a, tampered).reason, "invalid_trace")

    def test_no_production_never_invents_a_menu(self):
        trace = self.trace(own=(unit(1, "town_center"),))
        self.assertEqual(trace.actions[0].item, "villager")
        self.assertIsNone(range_menu(trace, index=0, version=1, seat=1, generation=1, match="test"))
        self.assertEqual(self.check(advisor(lambda _: ALT), None).reason, "no_alternative")

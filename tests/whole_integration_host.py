"""Read-only integration contract and artificial clock faults. No Session is started."""
from dataclasses import replace
from types import SimpleNamespace as Box
from unittest import TestCase
from unittest.mock import Mock

from sim.session import Session
from whole_game.protocol import Beat
from training.loop.protocol import digest

from opening_policy import integration as edge
from opening_policy.network import ActorCritic
from opening_policy.ordinary import Trial, _barrier, identify
from opening_policy.small_batch import first_batch
from opening_policy.treasury import FARM_MIXED
from tests.whole_ordinary_host import BUILD, bind, sample


class Constructor:
    """Capture only the arguments and the returned clock shape. Never build a host."""
    def __init__(self, config, *, seed, modes=None, book=None, reverse=False):
        self.beat = Beat("sample", 1, 0)
        self._session = Box(_spec=dict(reverse=reverse, seed=seed), seats=(1, 2),
                            manual=(1, 2), tick=0, turn=Box(index=0, tick=0), done=False)

    def step(self, beat, wake=None, *, ticks=None, faults=None):
        raise AssertionError("no writer allowed")


class Integration(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = ActorCritic.initial(seed=311, width=4)
        cls.c = ActorCritic.initial(seed=312, width=4)
        cls.plan = first_batch(build=digest("test-only"), before=cls.b.version, seed=12,
                               stream=410, resample_seed=2, exposed=(), ttl=24, save_ticks=180,
                               exclusive=FARM_MIXED, diversions=True, survey=True, temperature=1.1)
        cls.dev = cls.plan.evaluation(cls.c.version, expected=cls.plan.digest)

    def test_old_source_and_missing_review_cannot_open_a_game(self):
        actual = edge.inspect_host()
        self.assertEqual((actual.engine, actual.rules), (edge.ENGINE, edge.RULES))
        lookup = Mock(return_value=None)
        with self.assertRaisesRegex(ValueError, "blocked WHOLE-01|stale host review"):
            edge.open_driver(self.plan, self.plan.train[0], self.b, expected=self.plan.digest,
                             lookup=lookup)
        if "rejected-host-17db99d" in actual.blockers:
            self.assertIn("need-explicit-reverse-and-step", actual.blockers)
            lookup.assert_not_called()
        # A fixture-only driver cannot obtain real-session privileges by omitting the switch.
        d, _ = sample()
        reg = identify(d, build=BUILD).registration("sample")
        with self.assertRaisesRegex(ValueError, "blocked WHOLE-01|independent host review"):
            Trial(d, reg, build=BUILD, expected=reg.key)
        d.game._session = object.__new__(Session)  # no _start, world, or clock
        with self.assertRaisesRegex(ValueError, "fixtures cannot"):
            Trial(d, reg, build=BUILD, expected=reg.key, fixture=True)

    def test_review_binds_independent_evidence_and_installed_source(self):
        actual = edge.Installed(digest("adapter"), digest("mock-host"), edge.ENGINE, edge.RULES,
                                "ab.whole.v1", ())
        approved = edge.Review(actual, "1"*40, "2"*40, digest("test-only"))
        self.assertEqual(edge._authorize(actual, lambda _: approved, approved.build), approved)
        for result in (None, True, replace(approved, evidence="ok"),
                       replace(approved, host_commit=edge.REJECTED),
                       replace(approved, installed=replace(actual, adapter=digest("changed"))),
                       replace(approved, bot_commit="changed")):
            with self.assertRaises(ValueError):
                edge._authorize(actual, lambda _: result, None)
        with self.assertRaisesRegex(ValueError, "changed approved build"):
            edge._authorize(actual, lambda _: approved, digest("different"))
        with self.assertRaisesRegex(ValueError, "blocked"):
            edge._authorize(replace(actual, blockers=("unaccepted",)), lambda _: approved, None)
        with self.assertRaisesRegex(ValueError, "independent"):
            edge._authorize(actual, None, approved.build)

    def test_requires_explicit_keyword_instead_of_silent_kwargs(self):
        class Swallow(Constructor):
            def __init__(self, config, *, seed, **kwargs):
                raise AssertionError("only inspect signature")

        class WrongDefault(Constructor):
            def __init__(self, config, *, seed, modes=None, book=None, reverse=True):
                raise AssertionError("only inspect signature")

        self.assertTrue(edge._signature(Constructor))
        self.assertFalse(edge._signature(Swallow))
        self.assertFalse(edge._signature(WrongDefault))

    def test_one_constructor_per_direction_with_the_same_parent_and_stream(self):
        parent = None
        for row in self.plan.dev[:2]:
            for actor in (self.b, self.c):
                modes, options = edge._request(self.plan, row, actor, self.plan.digest,
                                               self.dev, self.dev.digest)
                self.assertEqual((options["greedy"], options["temperature"]), (True, 1.))
                self.assertEqual(options["exclusive"], tuple(sorted(FARM_MIXED)))
                current = (row.seed, row.config, modes, options)
                if parent is not None:
                    self.assertEqual(current, parent)
                parent = current
                spy = Mock(side_effect=Constructor)
                edge._construct(spy, row, modes)
                spy.assert_called_once_with(row.config, seed=row.seed, modes=modes,
                                            book=None, reverse=row.slot.fixture.reverse)
        self.assertEqual([x.slot.fixture.reverse for x in self.plan.dev[:2]], [False, True])
        train = self.plan.train[0]
        _, options = edge._request(self.plan, train, self.b, self.plan.digest, None, None)
        self.assertEqual((options["seed"], options["temperature"], options["greedy"]),
                         (train.slot.fixture.stream, 1.1, False))

    def test_policy_bind_on_a_synthetic_tape_has_no_implicit_step(self):
        from sim.session import Limits
        from sim.session.factory import specification
        from opening_policy.ordinary import Slot

        for row in (self.plan.train[0], self.plan.train[6], *self.plan.dev):
            dev = row in self.plan.dev
            actor = self.c if dev else self.b
            manifest = self.dev if dev else None
            pin = manifest.digest if dev else None
            modes, opts = edge._request(self.plan, row, actor, self.plan.digest, manifest, pin)
            d, _ = sample(reverse=row.slot.fixture.reverse)
            game = d.game
            s = game._session
            s.hz, s.interval_ticks = 2, 6
            s._spec = specification("match", row.config, row.seed, row.slot.fixture.reverse,
                                    None, d.players[1].rules, None, Limits())
            game._governors[1].name, game._governors[2].name = "balanced", row.opponent
            self.assertEqual(modes[1], game._states[1].modes)
            bound = edge._bind(game, self.plan, row, actor, opts)
            identity = identify(bound, build=self.plan.build)
            self.assertEqual(identity.model, actor.version)
            self.assertEqual(Slot(identity.conditions, identity.fixture, identity.exclusive), row.slot)
            if dev:
                ticket = manifest
            else:
                i = self.plan.train.index(row)
                ticket = self.plan.bind_training(i, bound, expected=self.plan.digest)
                pin = ticket.key
            Trial(bound, ticket, build=self.plan.build, expected=pin, fixture=True)
            self.assertFalse(s.calls)
            s.referee_events.assert_not_called()

    def test_wrong_slot_model_or_controls_stop_before_construction(self):
        t, d = self.plan.train[0], self.plan.dev[0]
        changed = replace(self.plan, controls=replace(self.plan.controls, ttl=10))
        for p, r, model, manifest, key in (
                (self.plan, d, self.b, None, None),
                (self.plan, t, self.c, None, None),
                (self.plan, t, self.b, self.dev, self.dev.digest),
                (self.plan, d, self.b, self.dev, "wrong"),
                (changed, t, self.b, None, None)):
            with self.assertRaises(ValueError):
                edge._request(p, r, model, p.digest, manifest, key)

    def test_ignored_reverse_wrong_seed_or_unknown_start_is_never_retried(self):
        row = self.plan.dev[1]
        for change in (lambda s: s._spec.update(reverse=False),
                       lambda s: s._spec.update(reverse=1),
                       lambda s: s._spec.update(seed=row.seed+1),
                       lambda s: setattr(s.turn, "index", 1)):
            def wrong(*args, **kwargs):
                game = Constructor(*args, **kwargs)
                change(game._session)
                return game
            spy = Mock(side_effect=wrong)
            with self.assertRaisesRegex(ValueError, "unexpected direction"):
                edge._construct(spy, row, {})
            spy.assert_called_once()
        spy = Mock(side_effect=RuntimeError("uncertain construction"))
        with self.assertRaisesRegex(RuntimeError, "uncertain"):
            edge._construct(spy, row, {})
        spy.assert_called_once()


class Clock(TestCase):
    def test_lease_expiry_and_real_end_may_shorten_one_submission(self):
        beat = Beat("probe", 1, 0)
        after = replace(beat, tick=2)
        s = Box(tick=2, hz=2, done=False, interval_ticks=6,
                turn=Box(tick=2, time=1., index=1, status="running"))
        rows = {k: Box(beat=beat, seat=k, ticks=2, awake=k == 1, grants={}) for k in (1, 2)}
        turn = (rows, {1: Box(ticks=2)})
        args = (beat, after, s, (1, 2), 1, turn, 1, 8)
        with self.assertRaisesRegex(ValueError, "duration"):
            _barrier(*args)
        rows[1].grants[9] = Box(expires=2)
        _barrier(*args)
        rows[1].grants.clear()
        s.done, s.turn.status = True, "win"
        _barrier(*args)
        rows[2].grants[12] = Box(expires=1)
        with self.assertRaisesRegex(ValueError, "duration"):
            _barrier(*args)

    def test_faults_fail_on_the_same_call_without_retry_or_referee(self):
        for fault in ("repeat", "skip", "stale", "no-progress", "missing", "duration", "seat",
                      "generation", "mirror", "time", "missing-decision", "uncertain"):
            with self.subTest(fault=fault):
                d, _ = sample()
                run, _ = bind(d)
                g, send = d.game, d.step
                s = g._session

                def corrupt(beat):
                    rows, decisions = send(beat)
                    if fault == "repeat":
                        send(g.beat)
                    elif fault == "skip":
                        s.turn = replace(s.turn, index=2)
                    elif fault == "stale":
                        rows[2] = replace(rows[2], beat=g.beat)
                    elif fault == "no-progress":
                        g._beat = beat
                        s.tick = 0
                        s.turn = replace(s.turn, tick=0, time=0.)
                    elif fault == "missing":
                        del rows[2]
                    elif fault == "duration":
                        rows[2] = replace(rows[2], ticks=1)
                    elif fault == "seat":
                        rows[1] = replace(rows[1], seat=2)
                    elif fault == "generation":
                        g._beat = replace(g.beat, generation=2)
                    elif fault == "mirror":
                        s._spec["reverse"] = True
                    elif fault == "time":
                        s.turn = replace(s.turn, time=2.)
                    elif fault == "missing-decision":
                        decisions.clear()
                    else:
                        raise ValueError("unknown completion")
                    return rows, decisions

                d.step = corrupt
                with self.assertRaises(ValueError):
                    run.step()
                for repeat in (run.step, run.close):
                    with self.assertRaisesRegex(ValueError, "closed or failed"):
                        repeat()
                self.assertEqual(len(s.calls), 2 if fault == "repeat" else 1)
                s.referee_events.assert_not_called()

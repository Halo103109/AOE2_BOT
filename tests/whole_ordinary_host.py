"""Artificial ordinary 1v1 receipts. No World, gameplay model or optimization."""
from dataclasses import replace
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Box
from unittest import TestCase
from unittest.mock import Mock

from sim.session.core import Step

from opening_policy.archive import publish, restore
from opening_policy.batch import Episode, inspect_batch
from opening_policy.bridge import Campaign
from opening_policy.comparison import Manifest, Played, compare
from opening_policy.credit import FULL
from opening_policy.memory import Recurrent
from opening_policy.network import ActorCritic
from opening_policy.ordinary import Trial, identify
from opening_policy.settlement import _handles, _observed_order
from tests.test_campaign_survey import GuardedMap, allowed
from tests.whole_campaign_host import campaign
from tests.whole_settlement_host import event, receipts
from tests.whole_temporary_host import gather_frames


BUILD = "reviewed-fixture-build"


def sample(*, seat=1, reverse=False, seed=19, greedy=False, memory=False, survey=False,
           diversion=True, stream=6522, temp=1., version=13, steps=5, spacing=36):
    initial = gather_frames()[:steps+1]
    own = tuple(replace(v, owner=seat, own=tuple(u for u in v.own if u.id == 5)) for v in initial)
    other = tuple(replace(v, owner=3-seat, own=()) for v in initial)
    views = {seat: own, 3-seat: other}
    d = campaign(views, {seat: {}})
    a = ActorCritic.initial(seed=version, width=4)
    if memory:
        a = Recurrent.attach(a, seed=14)
    rules = d.players[seat].rules
    d.players[seat] = a.controller(rules, match="fixture", generation=1, seat=seat, seed=stream,
                                   ttl=24, save_ticks=12, diversions=diversion, greedy=greedy,
                                   temperature=temp)
    s = d.game._session
    if survey:
        s.terrain = GuardedMap(40, 40, allowed(own[0], rules))
        d = Campaign(d.game, d.players, survey=True)
    for k, g in d.game._governors.items():
        g.name = "native" if k == seat else "ordinary"
    names = tuple(d.game._governors[k].name for k in (1, 2))
    cfg = dict(teams=[None, None], ages=[], terrain="open", spacing=spacing, hz=10,
               limit_s=1, strategies=names)
    s._spec = dict(mode="match", config=cfg, seed=seed, reverse=reverse, interval=.2,
                   book={"plans": {"native": {}, "ordinary": {}}})
    sites = {-101: (), -404: (), -3: (), -17: ()}
    s._world = Box(systems=None, victory="conquest",
                   players={seat: Box(resources=sites, handles={900: 1}),
                            3-seat: Box(resources={-404: ()}, handles={905: 1})})
    s.turn = Step(0, 0, 0., "running", ())
    s.referee_events = Mock(side_effect=AssertionError("premature referee access"))
    send = s.step

    def submit(batches, *, ticks):
        send(batches, ticks=ticks)
        s.done = s.index == steps
        s.turn = Step(s.index, s.tick, s.tick/s.hz, "win" if s.done else "running",
                      (seat,) if s.done else ())
        return s.turn

    s.step = submit
    return d, a


def bind(d):
    identity = identify(d, build=BUILD)
    ticket = identity.registration("training-set")
    return Trial(d, ticket, build=BUILD, expected=ticket.key, fixture=True), ticket


def finish(trial, *, status="win", winners=(1,), cause="conquest", transform=None):
    while not trial.step():
        pass
    s = trial._session
    s.referee_events.assert_not_called()
    s.turn = replace(s.turn, status=status, winners=winners)
    if cause != "conquest":
        s._world.systems = Box(endgame=Box(reason=cause))
    logs = []
    for turn in trial._turns:
        for e in receipts(turn):
            if e.get("verb") == "gather":
                nodes = tuple(s._world.players[e["owner"]].resources)
                e["target"] = nodes[-e["target"]-1]
            logs.append(e)
    logs.append(event(s.tick, 0, "ended", status=status, winners=list(winners)))
    if transform:
        transform(logs)
    s.referee_events = Mock(return_value=tuple(logs))
    return trial.close()


class Ordinary(TestCase):
    def test_worker_order_to_private_event_to_public_record(self):
        d, a = sample()
        trial, reg = bind(d)
        closed = finish(trial)
        record = closed.result
        self.assertIs(type(record), Episode)
        self.assertEqual(reg.fixture.opponent, "sim-governor/ordinary")
        self.assertEqual((closed.status, closed.cause, record.target), ("win", "conquest", "win"))
        self.assertEqual([r.outcomes[0].status for r in record.decisions],
                         ["accepted", "paused", "diverted", "paused", "resumed"])
        self.assertEqual([r.outcomes[0].action.target for r in record.decisions], [-1, 0, -2, 0, 0])
        with TemporaryDirectory() as folder:
            seal = publish(folder, reg, a, record)
            again = restore(folder, reg, a, expected=seal)
            self.assertEqual(record, again)
        self.assertEqual(len(d.game._session.calls), 5)
        d.game._session.referee_events.assert_called_once_with()
        for fn in (trial.close, trial.step):
            with self.assertRaisesRegex(ValueError, "closed"):
                fn()
        d.game._session.referee_events.assert_called_once_with()
        self.assertNotIn("-404", repr(record))

    def test_draw_defeat_and_deadline_semantics_for_both_seats(self):
        cases = [("win", (1,), "conquest", "loss"), ("win", (2,), "conquest", "win"),
                 ("draw", (), "conquest", "draw"), ("timeout", (), "timeout", "unresolved"),
                 ("draw", (), "time", "unresolved"), ("win", (2,), "score", "unresolved"),
                 ("win", (2,), "unknown-cause", "unresolved")]
        for status, winners, cause, target in cases:
            with self.subTest(status=status, cause=cause, winners=winners):
                d, a = sample(seat=2)
                trial, reg = bind(d)
                result = finish(trial, status=status, winners=winners, cause=cause).result
                self.assertEqual(result.target, target)
                if target == "unresolved":
                    summary = inspect_batch(a, a, [result], roster={reg.match: reg.fixture.family},
                                            held_out=(), schedule=FULL)
                    self.assertEqual((summary.unresolved, summary.gradient, summary.loss), (1, None, None))

    def test_cannot_invent_a_result_or_replace_the_target(self):
        def mismatch(logs):
            first = next(e for e in logs if e.get("verb") == "gather")
            first["target"] = -404  # valid site, wrong seat-local handle

        def unknown(logs):
            next(e for e in logs if e.get("verb") == "gather")["target"] = -999

        for transform in (mismatch, unknown, lambda l: l.pop(), lambda l: l.append(l[-1]),
                          lambda l: l[-1].update(winners=[2]), lambda l: l[-1].update(tick=9),
                          lambda l: l[-1].update(status="timeout"),
                          lambda l: l[-1].update(reason="score")):
            d, _ = sample()
            trial, _ = bind(d)
            with self.assertRaises(ValueError):
                finish(trial, transform=transform)
            with self.assertRaisesRegex(ValueError, "closed"):
                trial.close()
            d.game._session.referee_events.assert_called_once_with()

    def test_public_targets_and_private_rejections(self):
        d, _ = sample()
        s = d.game._session
        handles = _handles(s, (1, 2))
        raw = event(4, 7, "rejected", owner=1, verb="gather", target=-404,
                    item="", point=None, reason="occupied")
        self.assertEqual(_observed_order(raw, handles)[4:], (-2, None, False, "rejected"))
        self.assertEqual(_observed_order(dict(raw, owner=2), handles)[4], -1)
        for k, actor in ((1, 900), (2, 905)):
            row = dict(raw, owner=k, verb="attack", target=actor, reason="no_landing")
            self.assertEqual(_observed_order(row, handles)[4:], (1, None, False, "rejected"))
            with self.assertRaisesRegex(ValueError, "unmapped"):
                _observed_order(dict(row, owner=3-k), handles)

    def test_mirror_and_permissions_come_from_the_host_not_the_label(self):
        d, a = sample(greedy=True)
        i = identify(d, build=BUILD)
        mirror = replace(i.fixture, reverse=True)
        b = ActorCritic.initial(seed=14, width=4)
        plan = Manifest(i.conditions, a.version, b.version, "dev", (i.fixture, mirror), (), 3)
        rows = []
        for direction in (True, False):
            for model in (13, 14):
                candidate, _ = sample(greedy=True, reverse=direction, version=model)
                candidate.game._match_id = f"eval-{direction}-{model}"
                candidate.game._reset(1)
                p = candidate.players[1]
                p.identity = (candidate.game._match_id, 1, 1)
                trial = Trial(candidate, plan, build=BUILD, expected=plan.digest, fixture=True)
                result = finish(trial).result
                self.assertIs(type(result), Played)
                self.assertEqual(result.fixture.reverse, direction)
                rows.append(result)
        self.assertEqual(compare(plan, rows, expected=plan.digest).status, "development-only")
        # Relabelling the actual direction breaks slot uniqueness.
        with self.assertRaisesRegex(ValueError, "slot"):
            compare(plan, [*rows[:-1], replace(rows[-1], fixture=mirror)], expected=plan.digest)
        for kw in (dict(diversion=False), dict(temp=.5), dict(seed=20), dict(survey=True),
                   dict(stream=3), dict(spacing=42)):
            other, _ = sample(greedy=True, **kw)
            with self.assertRaisesRegex(ValueError, "evaluation slot"):
                Trial(other, plan, build=BUILD, expected=plan.digest, fixture=True)
            self.assertFalse(other.game._session.calls)
        with self.assertRaisesRegex(ValueError, "training slot"):
            bind(d)

    def test_recurrent_and_survey_cannot_change_during_collection(self):
        d, a = sample(memory=True, survey=True)
        # Only free actions in this test, irrespective of the network's choice.
        d.game._states[1].modes["construction"] = "rule"
        trial, reg = bind(d)
        closed = finish(trial)
        self.assertTrue(closed.result.decisions[0].memory_after)
        with TemporaryDirectory() as folder:
            seal = publish(folder, reg, a, closed.result)
            self.assertEqual(restore(folder, reg, a, expected=seal), closed.result)
        for change in (lambda d: setattr(d.players[1], "ttl", 30),
                       lambda d: setattr(d.players[1], "save_ticks", 9),
                       lambda d: setattr(d.players[1], "diversions", False),
                       lambda d: setattr(d.players[1], "_exclusive", ("economy",)),
                       lambda d: d.game._states[1].modes.update(tactics="rule"),
                       lambda d: d._surveys.clear()):
            d, _ = sample(survey=True)
            trial, _ = bind(d)
            trial.step()
            change(d)
            with self.assertRaisesRegex(ValueError, "changed trial"):
                trial.step()
            self.assertEqual(len(d.game._session.calls), 1)

    def test_plain_layout_does_not_gain_independence_by_changing_streams(self):
        def fixture(**kwargs):
            return identify(sample(**kwargs)[0], build=BUILD).fixture

        plain = fixture()
        changed = fixture(seed=20)
        self.assertEqual(plain.family, changed.family)
        self.assertNotEqual(plain.opening, changed.opening)
        self.assertEqual(plain.opening, fixture(stream=31).opening)
        self.assertEqual(plain.opening, fixture(reverse=True).opening)
        self.assertNotEqual(plain.family, fixture(spacing=41).family)
        for data in ({}, {"enabled": False}):
            d, _ = sample()
            d.game._session._spec["book"]["landscape"] = data
            self.assertEqual(plain.family, identify(d, build=BUILD).fixture.family)
        d, _ = sample()
        d.game._session._spec["config"]["ages"] = [2, 1]
        with self.assertRaisesRegex(ValueError, "Dark Age"):
            identify(d, build=BUILD)

    def test_early_conquest_and_unfinished_or_conflicting_turns(self):
        d, _ = sample(steps=2)
        trial, _ = bind(d)
        with self.assertRaisesRegex(ValueError, "live match"):
            trial.close()
        d.game._session.referee_events.assert_not_called()
        self.assertEqual(finish(trial).tick, 4)
        d, _ = sample(steps=2)
        trial, _ = bind(d)
        with self.assertRaisesRegex(ValueError, "premature clock"):
            finish(trial, status="timeout", winners=(), cause="timeout")
        d, _ = sample()
        trial, _ = bind(d)
        d.step(d.game.beat)
        with self.assertRaisesRegex(ValueError, "skipped barrier"):
            trial.step()
        d.game._session.referee_events.assert_not_called()

    def test_preview_uses_the_pinned_book_without_opening_a_session(self):
        from unittest.mock import patch
        from sim.match import openings
        from sim.session import Limits, Session
        from sim.session.factory import specification
        from opening_policy.ordinary import preview
        from tests.test_campaign_policy import CONTROL

        d, actor = sample()
        book = openings()
        cfg = dict(hz=10, interval=.2, limit_s=1, strategies=["balanced", "rush"])
        args = dict(seed=19, stream=6522, seat=1, build=BUILD, modes={1: CONTROL},
                    ttl=24, save_ticks=12, diversions=True)
        with patch.object(Session, "_start", side_effect=AssertionError("no games")) as create:
            slot = preview(cfg, **args)
            mirror = preview(cfg, **args, reverse=True)
            self.assertEqual(mirror.fixture, replace(slot.fixture, reverse=True))
            self.assertEqual(slot.conditions, mirror.conditions)
            other = preview(dict(cfg, strategies=["balanced", "boom"]), **args)
            self.assertEqual(other.fixture, replace(slot.fixture, opponent="sim-governor/boom"))
            self.assertEqual(slot.conditions, other.conditions)
            self.assertEqual(slot.conditions.horizon, 10)
            self.assertNotEqual(slot.conditions, preview(cfg, **args, survey=True).conditions)
            self.assertNotEqual(slot.conditions, preview(cfg, **args, greedy=True).conditions)
            game = d.game
            game._session._spec = specification("match", cfg, 19, False, None,
                                                 d.players[1].rules, book, Limits())
            game._governors[1].name, game._governors[2].name = "balanced", "rush"
            ticket = slot.bind(d, build=BUILD, model=actor.version, plan="training-set")
            with self.assertRaisesRegex(ValueError, "unexpected training match"):
                mirror.bind(d, build=BUILD, model=actor.version, plan="training-set")
            with self.assertRaisesRegex(ValueError, "unexpected training match"):
                slot.bind(d, build="different", model=actor.version, plan="training-set")
            run = Trial(d, ticket, build=BUILD, expected=ticket.key, fixture=True)
            self.assertFalse(game._session.calls)
            self.assertEqual(finish(run).result.target, "win")
            create.assert_not_called()

    def test_model_and_inference_are_bound_before_commands(self):
        d, _ = sample()
        d.players[1].version = "claimed-weights"
        with self.assertRaisesRegex(ValueError, "weights"):
            bind(d)
        self.assertFalse(d.game._session.calls)
        d, _ = sample()
        d.players[1].score = lambda q: [0.] * len(q.options)
        with self.assertRaisesRegex(ValueError, "unbound actor"):
            bind(d)
        self.assertFalse(d.game._session.calls)
        d, _ = sample()
        d.game._session._spec["book"]["plans"].clear()
        with self.assertRaisesRegex(ValueError, "unknown ordinary plan"):
            bind(d)
        self.assertFalse(d.game._session.calls)

    def test_frozen_land_geometry_and_registered_aliases_without_sessions(self):
        from unittest.mock import patch
        from sim.session import Session
        from opening_policy import small_batch as sb
        from opening_policy.treasury import FARM_MIXED
        from training.loop.protocol import digest

        args = dict(build=BUILD, before=digest("fixture"), seed=100, stream=200,
                    resample_seed=5, ttl=24, save_ticks=180, exclusive=FARM_MIXED,
                    diversions=True, survey=True)
        def prior(s):
            return ((digest(("map-1v1", "open", s, None)), digest(("other-parent", s))),)

        with patch.object(Session, "_start", side_effect=AssertionError("no games")) as start:
            for a, b in ((27, 28), (31, 32), (35, 36), (39, 40), (43, 44), (47, 48)):
                self.assertEqual(sb._geometry(a), sb._geometry(b))
            self.assertNotEqual(sb._geometry(29), sb._geometry(30))
            self.assertNotEqual(sb._geometry(37), sb._geometry(38))
            plan = sb.first_batch(**args, exposed=prior(27)+prior(30)+prior(36))
            rows = plan.train+plan.dev[::2]
            self.assertEqual([r.spacing for r in rows],
                             [26, 29, 43, 33, 45, 41, 38, 37, 25, 47, 42, 32, 34, 39])
            self.assertEqual(len({sb._geometry(r.spacing) for r in rows}), 14)
            self.assertEqual([r.seed for r in rows], list(range(100, 114)))
            self.assertEqual([r.slot.fixture.stream for r in rows], list(range(200, 214)))
            for spacing in (31, 40, 44, 48):
                with self.assertRaisesRegex(ValueError, "exposed ordinary layout alias"):
                    sb.first_batch(**args, exposed=prior(spacing))
            for spacing in (28, 30, 35, 36, 40, 31):
                with patch.object(sb, "TRAIN", (("rush", spacing, 38),) + sb.TRAIN[1:]):
                    with self.assertRaisesRegex(ValueError, "reserved ordinary layout"):
                        sb.first_batch(**args, exposed=())
            start.assert_not_called()

    def test_first_batch_is_predeclared_without_sessions(self):
        from collections import Counter
        from unittest.mock import patch
        from sim.session import Session
        from opening_policy.small_batch import first_batch
        from opening_policy.treasury import DIRECT, FARM_MIXED

        actor = ActorCritic.initial(seed=13, width=4)
        args = dict(build=BUILD, before=actor.version, seed=100, stream=200, resample_seed=5,
                    ttl=24, save_ticks=180, exclusive=FARM_MIXED,
                    diversions=True, survey=True, temperature=1.1)
        with patch.object(Session, "_start", side_effect=AssertionError("no games")) as start:
            for blocked in (DIRECT, (*FARM_MIXED, "economy"), (*FARM_MIXED, "construction")):
                with self.assertRaisesRegex(ValueError, "mixed construction and economy"):
                    first_batch(**dict(args, exclusive=blocked), exposed=())
            plan = first_batch(**args, exposed=())
            self.assertEqual([r.opponent for r in plan.train[:2]], ["rush", "boom"])
            self.assertEqual(len(plan.train), 12)
            import json
            from pathlib import Path
            standard = Path(__file__).resolve().parents[1] / "four_net" / "standard.json"
            base = json.loads(standard.read_text(encoding="utf8"))["case"]["game"]
            for entry in plan.train + plan.dev:
                self.assertEqual(entry.config, dict(base, spacing=entry.spacing,
                                                    strategies=["balanced", entry.opponent]))
                self.assertEqual(entry.slot.conditions.horizon, 10800)
            self.assertEqual(plan.controls.ttl, 24)
            self.assertEqual(plan.controls.temperature, 1.1)
            self.assertNotEqual(plan.digest, replace(plan, controls=replace(plan.controls,
                                                               save_ticks=200)).digest)
            self.assertEqual(set(Counter((r.opponent, r.slot.fixture.reverse)
                                         for r in plan.train).values()), {3})
            self.assertEqual(len({r.slot.fixture.family for r in plan.train+plan.dev}), 14)
            self.assertEqual({sum(r.spacing for r in plan.train if r.opponent == name)
                              for name in ("rush", "boom")}, {219})
            self.assertEqual(len({r.seed for r in plan.train+plan.dev}), 14)
            self.assertEqual(len({r.slot.fixture.stream for r in plan.train+plan.dev}), 14)
            with self.assertRaisesRegex(ValueError, "new candidate"):
                plan.evaluation(actor.version, expected=plan.digest)
            # A second initial model exercises identity handling, never a training result.
            other = ActorCritic.initial(seed=14, width=4)
            dev = plan.evaluation(other.version, expected=plan.digest)
            self.assertEqual((len(dev.exposed), len(dev.fixtures)), (12, 4))
            self.assertEqual(len(compare(dev, [], expected=dev.digest).missing), 8)
            with self.assertRaisesRegex(ValueError, "new candidate"):
                plan.evaluation(other.version, expected="wrong")
            seen = plan.dev[0].slot.fixture
            with self.assertRaisesRegex(ValueError, "exposed opening"):
                first_batch(**args, exposed=((seen.family, seen.opening),))
            start.assert_not_called()

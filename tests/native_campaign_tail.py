"""In-memory endgames on the pinned SIM. No formal tickets, fit or game relaunch.

The only scenario edit is after six or seven normal diagnostic submissions.
Place towers and damaged town centers. The native simulation fires, kills, settles
queues, declares defeat, and resolves the last volley on its own clock.
"""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

from opening_policy import archive
from opening_policy.batch import _check_episode
from opening_policy.credit import CLOCK
from opening_policy.native import Audit, Native, verified_progress
from opening_policy.ordinary import Trial


def _volley(session, first, scenario):
    """Fixture only. No write to shots, defeat flags, tick, outcomes, events or SIM source."""
    w = session._world
    centers = {u.owner: u for u in w.units.values() if u.kind == "town_center"}
    for u in tuple(w.units.values()):
        if u.kind != "town_center" and (u.owner == first or scenario in ("return", "empty")):
            w.kill(u, 0)
    reverse = session._spec["reverse"]

    def tower(owner, x, y, ready):
        uid = w.spawn(owner, "tower", (x, y))
        w.units[uid].ready = ready

    def fire_at(k, dx, dy, ready):
        tc = centers[k]
        tower(3-k, tc.x + (-dx if reverse else dx), tc.y + dy, ready)

    centers[first].hp = 1
    early = 42 - w.tick + int(scenario == "inside")
    fire_at(first, 4, 0, 47-early)
    if scenario in ("return", "empty"):
        centers[3-first].hp = 1
        if scenario == "empty":
            fire_at(3-first, 4, 0, 47)
    if scenario != "immediate":
        fire_at(3-first if scenario == "return" else first, 0, 9, 48-early)
    if scenario == "timeout":
        # Stagger shots at a standing tower. Towers alone do not prevent conquest.
        for i, (k, x, y) in enumerate(((first, 6, 8), (3-first, 15, 6),
                                        (3-first, 15, 8), (3-first, 15, 10))):
            tower(k, w.grid.width-x if reverse else x, y, 47 - early + 2*i)
    session._views = {k: w.observe(k) for k in session.seats}


class NativeTail(TestCase):
    def play(self, first, scenario, reverse, *, damage=None):
        root = Path(self.enterContext(TemporaryDirectory()))
        native, actor = Native.short_pair(root / "records")
        job = native.job(int(reverse), actor.version)
        folder = root / "slot"
        folder.mkdir()
        step = Trial.step
        exports, commits, projectiles = [], [], []
        setup = 36 if scenario == "timeout" else 42

        def staged(trial):
            s, p = trial._session, trial._policy
            self.assertIs(type(trial._ticket), archive.DiagnosticRegistration)
            if s.tick == setup:
                _volley(s, first, scenario)
                original = s.referee_events

                def read():
                    self.assertTrue(s.done)
                    raw = list(original())
                    exports.append(raw)
                    if damage:
                        damage(raw)
                    return tuple(raw)

                s.referee_events = read
            before, active, frame = s.tick, s.active, p._frame
            done = step(trial)
            commits.append((before, s.tick, active))
            self.assertEqual(s.turn.index, len(commits))
            self.assertEqual(tuple(s._log[-1]["orders"]), tuple(map(str, active)))
            self.assertEqual(tuple(trial._turns[-1][1]), (1,) if 1 in active else ())
            self.assertEqual(p._frame is frame, 1 not in active)
            if s.tick == setup + 6 and not done:
                projectiles.extend(shot.due for shot in s._world.shots)
            return done

        # Exercise the real callback and the registered (ineligible) archive format.
        with patch.object(Trial, "step", staged):
            body = json.loads(json.dumps(native(folder, 1, job)))
        self.assertEqual(len(exports), 1)
        events, = exports
        self.assertEqual([e["event"] for e in events if e["event"] == "ended"], ["ended"])
        self.assertEqual(events[-1]["tick"], body["end"]["tick"])
        self.assertEqual(bool(projectiles), scenario != "immediate")
        self.assertTrue(all(due > setup + 6 for due in projectiles))
        parent = Audit(native, actor)
        target, ticket, episode = parent._materials(folder, job, body)
        self.assertEqual(ticket.split, "diagnostic")
        self.assertEqual(episode.tail.steps, tuple(commits[setup//6:]))
        self.assertEqual(body["end"]["commits"], len(commits))
        self.assertEqual(body["seal"]["wakes"], sum(1 in active for _, _, active in commits))
        self.assertEqual(body["seal"]["wakes"], len(episode.decisions))
        self.assertEqual(body["summary"]["decisions"], len(episode.decisions))
        self.assertEqual(episode.tail.defeats, tuple((e["tick"], e["owner"]) for e in events
                                                    if e["event"] == "defeated"))
        # This modified scenario can never pass admission as the untouched 27s pair.
        with self.assertRaisesRegex(ValueError, "not a closed diagnostic"):
            parent(folder, 1, job, body)
        self.assertFalse((root / "qualified").exists())
        credit = _check_episode(episode, actor, CLOCK, ticket.exclusive)
        self.assertEqual(credit.wake_count, len(episode.decisions))
        if target == "unresolved":
            self.assertEqual(credit.rows, ())
        else:
            self.assertEqual(credit.rows[-1].seconds,
                             (events[-1]["tick"] - episode.decisions[-1].wake.tick) / 2)
        return parent, folder, job, body, episode, events

    def test_final_volley_both_orientations_and_payment(self):
        for reverse in (False, True):
            for first, scenario in ((1, "miss"), (2, "miss"), (1, "return"), (2, "return"),
                                    (1, "empty"), (2, "inside"), (1, "immediate"), (1, "timeout")):
                with self.subTest(first=first, scenario=scenario, reverse=reverse):
                    _, _, _, body, ep, events = self.play(first, scenario, reverse)
                    target = {"return": "draw", "empty": "draw", "timeout": "unresolved"}.get(
                        scenario, "loss" if first == 1 else "win")
                    tick = {"timeout": 54, "inside": 49, "immediate": 48}.get(scenario, 50)
                    self.assertEqual((ep.target, ep.stop_tick), (target, tick))
                    self.assertEqual(ep.tail.defeats[0][0], {"inside": 47, "timeout": 42}.get(scenario, 48))
                    if scenario == "empty":
                        self.assertEqual(ep.tail.steps[-1][2], ())
                    if scenario == "return":
                        self.assertEqual(ep.tail.defeats, ((48, first), (50, 3-first)))
                    if scenario == "timeout":
                        self.assertTrue(any(e.get("impact", 0) > tick for e in events))
                        self.assertEqual(ep.tail.steps[1:], ((42, 48, (2,)), (48, 54, (2,))))
                    # One real TC order per seat. A death cancels the queued villager
                    # through the SIM's interrupted event, never a later completion.
                    jobs = []
                    for seat, row in enumerate(body["diagnostic"]["seats"], 1):
                        tc = row["initial"][0]
                        self.assertEqual(tc[2], [52 if reverse == (seat == 1) else 16, 34])
                        self.assertEqual(len(row["orders"]), 1)
                        queue, accepted, *rest = row["events"]
                        self.assertEqual((queue["event"], queue["tick"], queue["cost"],
                                          accepted["event"], accepted["actor"]),
                                         ("queued", 0, [50, 0, 0, 0], "accepted", tc[0]))
                        died = dict((k, t) for t, k in ep.tail.defeats).get(seat)
                        jobs.append([(e["event"], e["tick"]) for e in rest])
                        self.assertEqual(jobs[-1], [("interrupted", died)] if died else
                                         [("trained", 50)] if tick >= 50 else [])
                        if seat == 1:
                            outcome, = [o for d in ep.decisions for o in d.outcomes
                                        if o.action.actor == tc[0] and o.action.verb == "train"]
                            self.assertEqual((outcome.payment, outcome.cost, outcome.lost,
                                              outcome.completed), ("paid", (50, 0, 0, 0), died,
                                                                   50 if not died and tick >= 50 else None))
                    if __name__ == "__main__":
                        print(json.dumps(dict(reverse=reverse, first=first, case=scenario,
                                              target=target, end=body["end"], jobs=jobs,
                                              decisions=len(ep.decisions), seal=body["seal"]["digest"],
                                              eligible=False)), flush=True)

    def test_parent_refuses_conflicting_or_truncated_proofs(self):
        parent, folder, job, body, ep, _ = self.play(1, "miss", False)
        row = parent.native.batch.train[job["index"]]
        self.assertEqual(verified_progress(body["end"], row, decisions=8), ("loss", 8))
        for count in (7, 9, True, 8.0):
            with self.assertRaises(ValueError):
                verified_progress(body["end"], row, decisions=count)
        for field, mutate in (
            ("no tail", lambda r: r["end"].pop("tail")),
            ("skipped commit", lambda r: r["end"].update(commits=8)),
            ("wrong winner", lambda r: r["end"].update(winners=[1])),
            ("foreign cause", lambda r: r["end"].update(cause="resign")),
            ("resurrected", lambda r: r["end"]["tail"]["steps"][-1].__setitem__(2, [1, 2])),
            ("wrong owner", lambda r: r["end"]["tail"].update(defeats=[[48, 2]])),
            ("no defeat", lambda r: r["end"]["tail"].update(defeats=[])),
            ("double defeat", lambda r: r["end"]["tail"].update(defeats=[[48, 1], [49, 1]])),
            ("hidden boundary", lambda r: r["end"]["tail"]["steps"].pop(0)),
            ("forged tick", lambda r: r["end"]["tail"].update(defeats=[[47, 1]])),
            ("seal count", lambda r: r["seal"].update(wakes=9)),
            ("extra payment", lambda r: r["summary"].update(paid=4)),
            ("missing endpoint", lambda r: r["end"]["tail"]["steps"][-1].__setitem__(1, 49)),
        ):
            with self.subTest(field=field):
                bad = deepcopy(body)
                mutate(bad)
                with self.assertRaises(ValueError):
                    parent._materials(folder, job, bad)
        debit = ep.decisions[0]
        outcome, = [o for o in debit.outcomes if o.action.verb == "train"]
        for changed in (replace(outcome, lost=ep.stop_tick + 1), replace(outcome, completed=49)):
            altered = replace(debit, outcomes=tuple(changed if o is outcome else o for o in debit.outcomes))
            with self.assertRaisesRegex(ValueError, "payment endpoint"):
                _check_episode(replace(ep, decisions=(altered, *ep.decisions[1:])),
                               parent.before, CLOCK, row.slot.exclusive)
        prior = ep.decisions[-1]
        for malformed in (replace(ep, tail=None), replace(ep, target="win"),
                          replace(ep, decisions=ep.decisions[:-1]),
                          replace(ep, decisions=ep.decisions + (prior,)),
                          replace(ep, decisions=ep.decisions[:-1] + (replace(prior, ticks=8),))):
            with self.assertRaises(ValueError):
                _check_episode(malformed, parent.before, CLOCK, row.slot.exclusive)

    def test_live_barrier_refuses_resurrection_and_extra_or_missing_receipts(self):
        from tests.whole_ordinary_host import bind, sample
        for fault in ("resurrection", "phantom-wake", "missing-row", "stale-reply"):
            driver, _ = sample()
            trial, _ = bind(driver)
            send, s = driver.step, trial._session

            def corrupt(beat):
                rows, decisions = send(beat)
                if s.index == 1:
                    s.required = s.active = (2,)
                elif fault == "resurrection":
                    s.required = s.active = (1, 2)
                elif fault == "phantom-wake":
                    decisions[1] = trial._turns[0][1][1]
                elif fault == "missing-row":
                    rows.clear()
                else:
                    rows[2] = trial._turns[0][0][2]
                return rows, decisions

            driver.step = corrupt
            self.assertFalse(trial.step())
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                trial.step()
            with self.assertRaisesRegex(ValueError, "closed or failed"):
                trial.step()
            self.assertEqual(len(s.calls), 2)
            s.referee_events.assert_not_called()

    def test_closed_referee_rejects_false_historical_seats_orders_and_debits(self):
        def remove(rows, kind):
            rows.remove(next(e for e in rows if e["event"] == kind))

        def alter(rows, **change):
            next(e for e in rows if e["event"] == "defeated").update(change)

        def late_order(rows):
            order = next(e for e in rows if e["event"] == "accepted" and e["owner"] == 1)
            rows.insert(-1, dict(order, tick=50))

        for field, damage in (
            ("defeat", lambda rows: remove(rows, "defeated")),
            ("wrong owner", lambda rows: alter(rows, owner=2)),
            ("wrong actor", lambda rows: alter(rows, actor=False)),
            ("late defeat", lambda rows: alter(rows, tick=49)),
            ("duplicate terminal", lambda rows: rows.append(rows[-1])),
            ("event after end", lambda rows: rows.append(dict(rows[-1], event="miss"))),
            ("missing charge", lambda rows: remove(rows, "queued")),
            ("posthumous order", late_order),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.play(1, "miss", True, damage=damage)


if __name__ == "__main__":
    main()

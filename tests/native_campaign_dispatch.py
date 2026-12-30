"""Two public 27-second native checks. No review substitution, training records or optimizer."""
from dataclasses import asdict
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
from unittest import TestCase

from pi_parallel.runner import Limits
from training.loop.protocol import digest, encode, require
from whole_game.host import WholeGame

from opening_policy.bridge import Campaign
from opening_policy.collection import Group
from opening_policy.integration import inspect_host
from opening_policy.memory import Recurrent
from opening_policy.network import ActorCritic
from opening_policy.ordinary import _one_barrier, _settings, _terminal, identify
from opening_policy.settlement import _reconcile
from opening_policy.small_batch import _config
from opening_policy.treasury import DIRECT, FARM_MIXED


def _probe(folder, i, job):
    # This deliberately cannot be a registered Trial. Only diagnostic receipts leave this process.
    require(job["installed"] == digest(asdict(inspect_host())), "changed code")
    modes = {1: {k: "policy" for k in (*DIRECT, "lifecycle")}}
    game = WholeGame(dict(_config("rush", 36), limit_s=27), seed=17, modes=modes,
                     book=None, reverse=job["reverse"])
    s = game._session
    model = Recurrent.attach(ActorCritic.initial(seed=17), seed=28)
    policy = model.controller(game._governors[1].rules, match=game.beat.match_id,
                              generation=1, seat=1, seed=93, ttl=24, save_ticks=180,
                              exclusive=FARM_MIXED, diversions=True, greedy=False, temperature=1.)
    driver = Campaign(game, {1: policy}, survey=True)
    identity = identify(driver, build="short-check")
    require(identity.fixture.reverse is job["reverse"] and identity.conditions.seat == 1
            and s.manual == s.seats == (1, 2), "wrong mirror")
    initial = [s.observe(k) for k in s.seats]
    tc, = (u.id for u in initial[0].own if u.kind == "town_center")
    turns, settings = [], _settings(driver, 1)
    while not s.done:
        turns.append(_one_barrier(driver, game.beat, identity.conditions, len(turns)+1, settings))

    rows, events, _ = _reconcile(driver, turns)
    last, reason, label = _terminal(s, events, len(turns), identity.conditions)
    orders = [(reply.serial, reply.command.source) for records, _ in turns
              for reply in records[1].replies if reply.command.order.actor == tc]
    paid = [(o.payment, o.cost, o.completed) for row in rows[1] for o in row.outcomes
            if o.action.actor == tc and o.action.verb == "train" and o.status == "accepted"]
    # Only the post-game auditor compares the physical placement of both seats.
    return dict(diagnostic=True, pid=os.getpid(), job=digest(job), match=identity.match,
                owners=[v.owner for v in initial], width=len(s.terrain[0]),
                placements=[[(u.kind, u.pos) for u in v.own] for v in initial],
                commands=orders, payments=paid, food=s.observe(1).stock[0],
                commits=last.index, ticks=last.tick, cause=reason, label=label,
                count=sum(len(row.executions) for row in rows[1]))


def _audit(folder, i, job, body):
    require(body["diagnostic"] is True and body["job"] == digest(job)
            and body["owners"] == [1, 2] and body["width"] == 68
            and body["placements"][0][0] == ["town_center", [52 if job["reverse"] else 16, 34]]
            and body["placements"][1][0] == ["town_center", [16 if job["reverse"] else 52, 34]]
            and body["commands"] == [[[1, 0], "policy"]]
            and body["payments"] == [["paid", [50, 0, 0, 0], 50]] and body["food"] == 150
            and body["commits"] == 9 and body["ticks"] == 54
            and body["cause"] == "timeout" and body["label"] == "unresolved", "wrong native audit")
    return body["label"]


def _group(root):
    installed = inspect_host()
    require(not installed.blockers, "unrepaired host")
    jobs = tuple(dict(reverse=r, installed=digest(asdict(installed))) for r in (False, True))
    return Group(root, jobs, Limits(workers=1), plan=digest(("probe-v1", jobs)),
                 phase="probe", play=_probe, audit=_audit)


def probe(root):
    start = monotonic_ns()
    first = _group(root).run()
    elapsed = monotonic_ns() - start
    again = _group(root).run()
    require(first == again == _group(root).verified() and len(first) == 2
            and len(list((root / "attempts").iterdir())) == 1, "replayed diagnostic")
    left, right = first
    require(left.receipt["match"] != right.receipt["match"], "duplicate session")
    for a, b in zip(left.receipt["placements"], right.receipt["placements"], strict=True):
        require([[kind, [68-x, y]] for kind, (x, y) in a] == b, "not a physical mirror")
    report = []
    for row in first:
        data, resource = row.receipt, row.resource
        require(data["pid"] == resource["pid"] != os.getpid() and resource["rss"] > 0,
                "not a measured child")
        report.append(dict(reverse=row.position == 2, pid=data["pid"], centers=[
            side[0][1] for side in data["placements"]], serial=data["commands"],
            payments=data["payments"], food=data["food"], ticks=data["ticks"],
            commits=data["commits"], executions=data["count"], label=row.target,
            rss=resource["rss"], sampled_peak=resource["sampled_peak"],
            observed_ns=resource["observed_ns"]-resource["launch_ns"],
            worker_ns=resource["end"]-resource["start"],
            proof=row.qualification))
    return dict(training_eligible=False, workers=1, queue_ns=elapsed, games=report,
                recovered=len(again), relaunched=0)


class NativeDispatch(TestCase):
    def test_mirror_and_resource_restart(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "probe"
            proof = probe(root)
            self.assertEqual(proof["recovered"], 2)
            # No repair from complete output alone, including the otherwise valid result.
            (root / "qualified" / "1.json.gz").rename(root / "lost.gz")
            with self.assertRaisesRegex(ValueError, "HOLD"):
                _group(root).run()
            self.assertEqual(len(list((root / "attempts").iterdir())), 1)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        print(encode(probe(Path(tmp).resolve() / "probe")).decode())

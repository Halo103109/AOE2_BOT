"""Offline unit tests and boundary cases for training.apprentice.raid_review."""
from __future__ import annotations

from copy import deepcopy
import json
from random import Random
import unittest

from training.apprentice.raid_review import BUCKETS, PATH_MARGIN_MIN, SPEAR_GAP_MIN, WORKER_ACTIONS, diagnose

_BASE = ["keep", "guard", "withdraw"]


def _step(legal=_BASE, *, wm=99999, wg=99999, sm=99999, sg=99999, topic="cavalry", group="g:0"):
    return {"topic": topic, "group": group, "legal": list(legal),
            "x": {"worker_path_margin": wm, "worker_spear_gap": wg, "second_path_margin": sm, "second_spear_gap": sg}}


def _rep(decisions, worker=0):
    return {"outcome": {"worker": worker, "dealt": worker, "received": 0, "dead": 0}, "decisions": decisions}


class RaidReviewTest(unittest.TestCase):
    def test_buckets_priority_json_and_purity(self):
        self.assertEqual(diagnose([_step(), _step()], _rep([(0, "withdraw", True), (12, "withdraw", False)], 0.0)),
                         dict(steps=2, exposed_steps=0, pursue_steps=0, safe_steps=0,
                              skipped_safe_steps=0, withdraw_steps=2, guard_steps=0, bucket="no_worker_option"))
        # Absent second worker has 99999 sentinels and must NOT make primary-filtered step safe.
        t_filt, r_filt = [_step([*_BASE, "attack_economy"], wm=40, wg=300), _step()], _rep([[0, "withdraw", True], [12, "keep", False]], 0)
        snap = (deepcopy(t_filt), deepcopy(r_filt))
        out = diagnose(t_filt, r_filt)
        self.assertEqual((t_filt, r_filt), snap)
        json.dumps(out, allow_nan=False)
        self.assertEqual((out["bucket"], out["exposed_steps"], out["safe_steps"], out["withdraw_steps"]), ("filtered_only", 1, 0, 1))
        raw = json.loads(json.dumps(_rep([(0, "withdraw", True)], 0)))
        self.assertEqual(diagnose([_step([*_BASE, "attack_economy"], wm=80, wg=250)], raw),
                         dict(steps=1, exposed_steps=1, pursue_steps=0, safe_steps=1,
                              skipped_safe_steps=1, withdraw_steps=1, guard_steps=0, bucket="missed_filtered_window"))
        t_ord = [_step([*_BASE, "attack_economy"], wm=80, wg=250), _step([*_BASE, "attack_economy"], wm=-20, wg=100)]
        o = diagnose(t_ord, _rep([(0, "guard", True), (12, "attack_economy", True)], 0))
        self.assertEqual((o["bucket"], o["pursue_steps"], o["safe_steps"], o["skipped_safe_steps"]), ("ordered_no_hit", 1, 1, 1))
        self.assertEqual(diagnose(t_ord, _rep([(0, "attack_economy", True), (12, "keep", False)], 12.5))["bucket"], "hit")

    def test_second_worker_thresholds_and_guard_auto_attack(self):
        eq = [
            _step([*_BASE, "attack_economy"], wm=PATH_MARGIN_MIN, wg=SPEAR_GAP_MIN + 1),
            _step([*_BASE, "attack_economy"], wm=PATH_MARGIN_MIN + 1, wg=SPEAR_GAP_MIN),
            _step([*_BASE, "attack_economy", "attack_second_worker"], wm=0, wg=0, sm=75, sg=231),
            _step([*_BASE, "attack_economy", "attack_second_worker"], wm=0, wg=0, sm=76, sg=230),
        ]
        self.assertEqual(diagnose(eq, _rep([(i * 12, "guard", i == 0) for i in range(4)], 0)),
                         dict(steps=4, exposed_steps=4, pursue_steps=0, safe_steps=0,
                              skipped_safe_steps=0, withdraw_steps=0, guard_steps=4, bucket="filtered_only"))
        sec = [_step([*_BASE, "attack_economy", "attack_second_worker"], wm=75, wg=230, sm=76, sg=231),
               _step([*_BASE, "attack_second_worker"], wm=0, wg=0, sm=76, sg=231)]
        self.assertEqual(diagnose(sec, _rep([(0, "attack_second_worker", True), (12, "withdraw", True)], 0)),
                         dict(steps=2, exposed_steps=2, pursue_steps=1, safe_steps=2,
                              skipped_safe_steps=1, withdraw_steps=1, guard_steps=0, bucket="ordered_no_hit"))
        self.assertEqual(diagnose([sec[0]], _rep([(0, "guard", True)], 0))["bucket"], "missed_filtered_window")
        # Guard auto-attack: no worker menu or pursuit, yet worker damage > 0 -> bucket is hit.
        self.assertEqual(diagnose([{"topic": "cavalry", "legal": _BASE, "x": {}}, _step()],
                                  _rep([(0, "guard", True), (12, "keep", False)], 10)),
                         dict(steps=2, exposed_steps=0, pursue_steps=0, safe_steps=0,
                              skipped_safe_steps=0, withdraw_steps=0, guard_steps=1, bucket="hit"))

    def test_invalid_inputs_raise_value_error(self):
        ok_t, ok_r = [_step([*_BASE, "attack_economy"], wm=80, wg=250)], _rep([(0, "guard", True)])
        bad_cases = [
            ([], _rep([])), (ok_r, ok_t), ("bad", ok_r), (ok_t, None), (ok_t, {"outcome": {"worker": 0}}),
            (ok_t, {"decisions": [(0, "guard", True)], "outcome": {}}), (ok_t, _rep([(0, "guard", True), (12, "keep", False)])),
            ([_step(topic="siege")], ok_r), ([_step(topic="naval")], ok_r), ([_step(group=1)], ok_r), ([_step(legal=[])], ok_r),
            ([_step(legal=["keep", "keep"])], _rep([(0, "keep", False)])), ([_step(legal=_BASE)], _rep([(0, "attack_economy", True)])),
            ([_step(), _step()], _rep([(12, "guard", True), (12, "keep", False)])), ([_step(), _step()], _rep([(12, "guard", True), (6, "keep", False)])),
            ([_step()], _rep([(-1, "guard", True)])), ([_step()], _rep([(True, "guard", True)])), ([_step()], _rep([(0, "keep", True)])),
            ([_step()], _rep([(0, "guard", 1)])), ([_step()], _rep([(0, "guard")])), ([_step()], _rep([(0, "guard", True)], -1)),
            ([_step()], _rep([(0, "guard", True)], float("nan"))), ([_step()], _rep([(0, "guard", True)], float("inf"))),
            ([_step()], _rep([(0, "guard", True)], True)),
            ([{"topic": "cavalry", "legal": [*_BASE, "attack_economy"], "x": {"worker_path_margin": 80}}], ok_r),
            ([{"topic": "cavalry", "legal": [*_BASE, "attack_economy"], "x": {"worker_path_margin": True, "worker_spear_gap": 250}}], ok_r),
        ]
        for trace, rep in bad_cases:
            with self.subTest(trace=trace, rep=rep), self.assertRaises(ValueError):
                diagnose(trace, rep)

    def test_multiseed_oracle_invariants(self):
        for seed in range(25):
            rng, trace, decs, tick = Random(seed), [], [], 0
            for _ in range(rng.randint(1, 12)):
                legal = [*_BASE, *(a for a in ("attack_economy", "attack_second_worker") if rng.random() < 0.5)]
                vals = {k: rng.choice((-20, 75, 76, 230, 231, 400)) for k in ("wm", "wg", "sm", "sg")}
                trace.append(_step(legal, **vals))
                choice = rng.choice(legal)
                decs.append([tick, choice, False if choice == "keep" else rng.choice((False, True))])
                tick += rng.randint(1, 12)
            worker = rng.choice((0, 0, 0, 10))
            out = diagnose(trace, _rep(decs, worker))
            exp_safe = sum((("attack_economy" in s["legal"] and s["x"]["worker_path_margin"] > 75 and s["x"]["worker_spear_gap"] > 230)
                            or ("attack_second_worker" in s["legal"] and s["x"]["second_path_margin"] > 75 and s["x"]["second_spear_gap"] > 230))
                           for s in trace)
            self.assertIn(out["bucket"], BUCKETS)
            self.assertTrue(all(type(v) is int and v >= 0 for k, v in out.items() if k != "bucket"))
            self.assertEqual((out["safe_steps"], out["pursue_steps"]), (exp_safe, sum(c in WORKER_ACTIONS for _, c, _ in decs)))
            self.assertTrue(out["skipped_safe_steps"] <= out["safe_steps"] <= out["exposed_steps"] <= out["steps"])

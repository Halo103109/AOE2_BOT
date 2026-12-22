"""Unit tests for tools.net_reward_timing (synthetic rows only)."""

from __future__ import annotations

import copy
import json
import math
import unittest

from tools.net_reward_timing import FIXED, POLICIES, summarize


def _scores(*vals: int | float) -> dict[str, int | float]:
    return dict(zip(POLICIES, vals, strict=True))


def _row(group: str, quiet: dict[str, object], raid: dict[str, object], **extra: object) -> dict[str, object]:
    return {"group": group, "quiet": quiet, "raid": raid, **extra}


class NetRewardTimingTests(unittest.TestCase):
    def test_mixed_probabilities_and_negative_gains(self) -> None:
        rows = [
            _row("s1", _scores(12, 0, 5, 8, 2, 8), _scores(0, 12, 5, 2, 8, 8)),
            _row("s2", _scores(8, 0, 3, 6, 0, 6), _scores(0, 8, 3, 0, 6, 6)),
        ]
        out = summarize(rows)
        self.assertEqual(out["quiet"], _scores(10.0, 0.0, 4.0, 7.0, 1.0, 7.0))
        self.assertEqual(out["raid"], _scores(0.0, 10.0, 4.0, 1.0, 7.0, 7.0))
        self.assertEqual(out["mix"], [
            {"p": 0.0, "fixed": "now_worker", "response": 7.0, "gain": -3.0},
            {"p": 0.25, "fixed": "now_worker", "response": 7.0, "gain": -0.5},
            {"p": 0.5, "fixed": "now_worker", "response": 7.0, "gain": 2.0},
            {"p": 0.75, "fixed": "now_army", "response": 7.0, "gain": -0.5},
            {"p": 1.0, "fixed": "now_army", "response": 7.0, "gain": -3.0},
        ])

    def test_cross_seed_selection_not_per_row(self) -> None:
        s1 = _scores(10, 0, 6, 0, 0, 7)
        s2 = _scores(0, 10, 6, 0, 0, 7)
        out = summarize([_row("s1", s1, s1), _row("s2", s2, s2)])
        # Cross-seed means: now_worker=5, now_army=5, hold=6 -> fixed='hold', gain=+1
        # (A broken per-row selector would take 10 on both rows and report gain=-3.)
        for entry in out["mix"]:
            self.assertEqual(entry["fixed"], "hold")
            self.assertEqual(entry["response"], 7.0)
            self.assertEqual(entry["gain"], 1.0)

    def test_respond_never_replaced_by_max_and_all_negative_gain(self) -> None:
        q = _scores(4, 2, 1, 3, 0, -2)
        r = _scores(1, 5, 2, 0, 3, -1)
        out = summarize([_row("s1", q, r)])
        self.assertEqual(out["quiet"]["respond"], -2.0)
        self.assertEqual(out["raid"]["respond"], -1.0)
        self.assertTrue(all(entry["gain"] < 0 for entry in out["mix"]))
        self.assertEqual(out["mix"][0], {"p": 0.0, "fixed": "now_worker", "response": -2.0, "gain": -6.0})
        self.assertEqual(out["mix"][-1], {"p": 1.0, "fixed": "now_army", "response": -1.0, "gain": -6.0})

    def test_tie_break_order_excludes_respond(self) -> None:
        for winner_idx, winner in enumerate(FIXED):
            vals = [0 if i < winner_idx else 5 for i in range(len(FIXED))] + [99]
            branch = _scores(*vals)
            with self.subTest(winner=winner):
                out = summarize([_row("s1", branch, branch)])
                for entry in out["mix"]:
                    self.assertEqual(entry["fixed"], winner)
                    self.assertEqual(entry["response"], 99.0)
                    self.assertEqual(entry["gain"], 94.0)

    def test_purity_row_order_extra_keys_and_large_floats(self) -> None:
        rows = [
            _row("s1", _scores(1, 2, 3, 4, 5, 6), _scores(6, 5, 4, 3, 2, 1), seed=1),
            _row("s2", _scores(2, 1, 0, -1, -2, 3), _scores(-1, 2, 3, 0, 1, 4), note="ok"),
        ]
        before = copy.deepcopy(rows)
        first = summarize(rows)
        self.assertEqual(rows, before)
        self.assertEqual(json.dumps(first), json.dumps(summarize(rows[::-1])))
        huge = _scores(1e308, 0, 0, 0, 0, 1e308)
        huge_out = summarize([_row("a", huge, huge), _row("b", huge, huge)])
        self.assertEqual(huge_out["mix"][0]["gain"], 0.0)

    def test_rejects_invalid_inputs(self) -> None:
        ok = _scores(1, 2, 3, 4, 5, 6)
        good = _row("s1", ok, ok)
        bad_cases = [
            None, [], (), {}, [None], [good, []],
            *([{**good, "group": g}] for g in ("", " \t", None, 1, True, b"s1")),
            [good, _row("s1", ok, ok)],
            *([{k: v for k, v in good.items() if k != f}] for f in ("group", "quiet", "raid")),
            *([_row("s1", b, ok)] for b in (None, [], {}, {**ok, "extra": 1}, {k: ok[k] for k in FIXED})),
            *([_row("s1", ok, b)] for b in (None, [], {}, {**ok, "extra": 1}, {k: ok[k] for k in FIXED})),
            *([_row("s1", {**ok, "respond": v}, ok)] for v in (True, False, None, "1", 1j, math.nan, math.inf, -math.inf, 10**400)),
            *([_row("s1", ok, {**ok, "respond": v})] for v in (True, False, None, "1", 1j, math.nan, math.inf, -math.inf, 10**400)),
            [_row("s1", _scores(-1e308, -1e308, -1e308, -1e308, -1e308, 1e308),
                  _scores(-1e308, -1e308, -1e308, -1e308, -1e308, 1e308))],
        ]
        for case in bad_cases:
            with self.subTest(case=repr(case)[:36]), self.assertRaises(ValueError):
                summarize(case)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

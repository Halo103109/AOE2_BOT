"""Unit tests for tools.net_queue_track.

Covers the two published redirected-order trajectories in
``experiments/teachers/ab-net-067-arabia-01.json`` and synthetic counterexamples
highlighting the boundary between aggregate unit-count signals (live/total) and
specific order completion attribution.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

from tools.net_queue_track import summarize

PUBLIC_FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "teachers"
    / "ab-net-067-arabia-01.json"
)
RESULT_KEYS = {
    "seconds",
    "first_pending_s",
    "first_gain_s",
    "first_drop_s",
    "censored",
}


class _SubInt(int):
    pass


def _issue(seconds: int, points: list[tuple[int, int, int]]) -> dict[str, object]:
    return {
        "seconds": seconds,
        "following": [
            {"seconds": sec, "live": live, "total": total}
            for sec, live, total in points
        ],
    }


class TestNetQueueTrack(unittest.TestCase):
    def test_public_ab_net_067_arabia_01_issues(self) -> None:
        data = json.loads(PUBLIC_FIXTURE.read_text(encoding="utf-8"))
        issues = data["trace"]["dual"]["issues"]
        snapshot = copy.deepcopy(issues)

        got = summarize(issues)
        self.assertEqual(issues, snapshot)
        self.assertEqual(
            got,
            [
                {
                    "seconds": 1036,
                    "first_pending_s": 5,
                    "first_gain_s": 30,
                    "first_drop_s": None,
                    "censored": False,
                },
                {
                    "seconds": 1342,
                    "first_pending_s": 5,
                    "first_gain_s": 30,
                    "first_drop_s": 35,
                    "censored": False,
                },
            ],
        )
        for row in got:
            self.assertEqual(set(row), RESULT_KEYS)
        self.assertEqual(json.loads(json.dumps(got, allow_nan=False)), got)

        # Narrowing horizon to 30 excludes the +35s drop on the second issue
        # while remaining uncensored because observations extend to +40s.
        self.assertEqual(
            summarize(issues, horizon=30),
            [
                {
                    "seconds": 1036,
                    "first_pending_s": 5,
                    "first_gain_s": 30,
                    "first_drop_s": None,
                    "censored": False,
                },
                {
                    "seconds": 1342,
                    "first_pending_s": 5,
                    "first_gain_s": 30,
                    "first_drop_s": None,
                    "censored": False,
                },
            ],
        )

        # Extending horizon to 41 marks both +40s-ending trajectories censored.
        self.assertEqual(
            summarize(issues, horizon=41),
            [
                {
                    "seconds": 1036,
                    "first_pending_s": 5,
                    "first_gain_s": 30,
                    "first_drop_s": None,
                    "censored": True,
                },
                {
                    "seconds": 1342,
                    "first_pending_s": 5,
                    "first_gain_s": 30,
                    "first_drop_s": 35,
                    "censored": True,
                },
            ],
        )

    def test_synthetic_counterexamples_count_signals_vs_order_completion(self) -> None:
        cases = [
            # 1. Masked completion: pending rises (+5s) then falls back at +30s
            #    while live stays at baseline 2 (e.g. a simultaneous combat loss
            #    offsets a completed unit -> no net live gain signal).
            _issue(
                100,
                [
                    (100, 2, 2),
                    (105, 2, 3),
                    (130, 2, 2),
                    (140, 2, 2),
                ],
            ),
            # 2. Pre-existing pending queue: starts at (live=1, total=2, gap=1).
            #    Completing that earlier queued unit lifts live to 2 (+15s) with
            #    no increase in total - live above the baseline gap of 1.
            _issue(
                200,
                [
                    (200, 1, 2),
                    (210, 1, 2),
                    (215, 2, 2),
                    (240, 2, 2),
                ],
            ),
            # 3. Live loss while total stays constant: total - live rises from 0
            #    to 1 at +5s without total ever rising, showing pending is only a
            #    count-difference signal and not proof of a newly queued order.
            #    Later recovery back to baseline 2 is not a net gain.
            _issue(
                300,
                [
                    (300, 2, 2),
                    (305, 1, 2),
                    (325, 2, 2),
                    (340, 2, 2),
                ],
            ),
            # 4. Pre-gain dip and post-gain partial dip: dropping below baseline
            #    BEFORE first_gain_s (+5s) must not trigger first_drop_s; dropping
            #    from 4 to 3 (+20s) stays above baseline 2; only falling to <= 2
            #    (+30s) records first_drop_s.
            _issue(
                400,
                [
                    (400, 2, 2),
                    (405, 1, 1),
                    (415, 4, 4),
                    (420, 3, 3),
                    (430, 1, 1),
                    (435, 0, 0),
                    (440, 0, 0),
                ],
            ),
            # 5. Cancelled/stalled queue: pending rises then disappears with no
            #    live gain.
            _issue(
                500,
                [
                    (500, 0, 0),
                    (505, 0, 1),
                    (520, 0, 0),
                    (540, 0, 0),
                ],
            ),
            # 6. Pending strictly after gain, and simultaneous pending+gain.
            _issue(
                600,
                [
                    (600, 1, 1),
                    (610, 2, 2),
                    (620, 2, 3),
                    (630, 1, 2),
                    (640, 1, 2),
                ],
            ),
            _issue(
                700,
                [
                    (700, 0, 0),
                    (710, 1, 2),
                    (740, 1, 1),
                ],
            ),
        ]

        self.assertEqual(
            summarize(cases, horizon=40),
            [
                {
                    "seconds": 100,
                    "first_pending_s": 5,
                    "first_gain_s": None,
                    "first_drop_s": None,
                    "censored": False,
                },
                {
                    "seconds": 200,
                    "first_pending_s": None,
                    "first_gain_s": 15,
                    "first_drop_s": None,
                    "censored": False,
                },
                {
                    "seconds": 300,
                    "first_pending_s": 5,
                    "first_gain_s": None,
                    "first_drop_s": None,
                    "censored": False,
                },
                {
                    "seconds": 400,
                    "first_pending_s": None,
                    "first_gain_s": 15,
                    "first_drop_s": 30,
                    "censored": False,
                },
                {
                    "seconds": 500,
                    "first_pending_s": 5,
                    "first_gain_s": None,
                    "first_drop_s": None,
                    "censored": False,
                },
                {
                    "seconds": 600,
                    "first_pending_s": 20,
                    "first_gain_s": 10,
                    "first_drop_s": 30,
                    "censored": False,
                },
                {
                    "seconds": 700,
                    "first_pending_s": 10,
                    "first_gain_s": 10,
                    "first_drop_s": None,
                    "censored": False,
                },
            ],
        )

    def test_window_boundaries_censoring_empty_and_generators(self) -> None:
        self.assertEqual(summarize([]), [])
        self.assertEqual(summarize(()), [])
        self.assertEqual(summarize(x for x in ()), [])

        # Exact boundary coverage (delta == horizon) is included and uncensored;
        # points beyond horizon are excluded from delays but count for uncensoring.
        boundary_issues = (
            # Exact boundary hit at +40s -> included, not censored
            _issue(100, [(100, 0, 0), (140, 1, 2)]),
            # Event only at +41s -> excluded from delays, still uncensored
            _issue(200, [(200, 0, 0), (241, 1, 2)]),
            # Ends at +39s -> partial events recorded, censored=True
            _issue(300, [(300, 0, 0), (310, 0, 1), (330, 1, 1), (339, 0, 0)]),
            # Single-point following at t=0 -> all None, censored=True
            _issue(0, [(0, 0, 0)]),
            # Gain at +20s, drop at +41s (past horizon) -> drop is None, uncensored
            _issue(500, [(500, 0, 0), (520, 1, 1), (541, 0, 0)]),
        )
        # Verify generator input works for both issues and following
        gen_issues = (
            {
                "seconds": item["seconds"],
                "following": (pt for pt in item["following"]),
            }
            for item in boundary_issues
        )
        self.assertEqual(
            summarize(gen_issues, horizon=40),
            [
                {
                    "seconds": 100,
                    "first_pending_s": 40,
                    "first_gain_s": 40,
                    "first_drop_s": None,
                    "censored": False,
                },
                {
                    "seconds": 200,
                    "first_pending_s": None,
                    "first_gain_s": None,
                    "first_drop_s": None,
                    "censored": False,
                },
                {
                    "seconds": 300,
                    "first_pending_s": 10,
                    "first_gain_s": 30,
                    "first_drop_s": 39,
                    "censored": True,
                },
                {
                    "seconds": 0,
                    "first_pending_s": None,
                    "first_gain_s": None,
                    "first_drop_s": None,
                    "censored": True,
                },
                {
                    "seconds": 500,
                    "first_pending_s": None,
                    "first_gain_s": 20,
                    "first_drop_s": None,
                    "censored": False,
                },
            ],
        )

        # Minimal positive horizon = 1
        self.assertEqual(
            summarize([_issue(10, [(10, 0, 0), (11, 1, 1), (12, 0, 0)])], horizon=1),
            [
                {
                    "seconds": 10,
                    "first_pending_s": None,
                    "first_gain_s": 1,
                    "first_drop_s": None,
                    "censored": False,
                }
            ],
        )

    def test_validation_rejects_malformed_inputs(self) -> None:
        # horizon must be keyword-only positive plain int
        with self.assertRaises(TypeError):
            summarize([], 40)  # type: ignore[misc]
        for bad_h in (True, False, 40.0, "40", None, _SubInt(40)):
            with self.subTest(bad_horizon=bad_h), self.assertRaises(TypeError):
                summarize([], horizon=bad_h)  # type: ignore[arg-type]
        for bad_h_val in (0, -1, -40):
            with self.subTest(bad_horizon_val=bad_h_val), self.assertRaises(ValueError):
                summarize([], horizon=bad_h_val)

        # issues container type
        for bad_issues in ("bad", b"bad", bytearray(b"x"), memoryview(b"x"), {}, set(), None, 123):
            with self.subTest(bad_issues=bad_issues), self.assertRaises(TypeError):
                summarize(bad_issues)  # type: ignore[arg-type]

        # issue element and required keys
        with self.assertRaises(TypeError):
            summarize([123])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            summarize([{"following": [{"seconds": 10, "live": 0, "total": 0}]}])
        with self.assertRaises(ValueError):
            summarize([{"seconds": 10}])

        # issue seconds type and sign
        for bad_sec in (True, 10.0, "10", None, _SubInt(10)):
            with self.subTest(bad_issue_sec=bad_sec), self.assertRaises(TypeError):
                summarize([{"seconds": bad_sec, "following": []}])
        with self.assertRaises(ValueError):
            summarize([_issue(-1, [(-1, 0, 0)])])

        # following container type and emptiness
        for bad_follow in ("bad", b"bad", {}, set(), None, 5):
            with self.subTest(bad_follow=bad_follow), self.assertRaises(TypeError):
                summarize([{"seconds": 10, "following": bad_follow}])
        with self.assertRaises(ValueError):
            summarize([{"seconds": 10, "following": []}])

        # point structure and required keys
        with self.assertRaises(TypeError):
            summarize([{"seconds": 10, "following": ["bad"]}])
        for missing_key in ("seconds", "live", "total"):
            pt = {"seconds": 10, "live": 0, "total": 0}
            del pt[missing_key]
            with self.subTest(missing_key=missing_key), self.assertRaises(ValueError):
                summarize([{"seconds": 10, "following": [pt]}])

        # point field types and non-negativity
        for field in ("seconds", "live", "total"):
            for bad_val in (True, False, 1.0, "1", None, _SubInt(1)):
                pt = {"seconds": 10, "live": 0, "total": 0}
                pt[field] = bad_val  # type: ignore[assignment]
                with self.subTest(field=field, bad_val=bad_val), self.assertRaises(TypeError):
                    summarize([{"seconds": 10, "following": [pt]}])

            neg_pt = {"seconds": 10, "live": 0, "total": 0}
            neg_pt[field] = -1
            with self.subTest(neg_field=field), self.assertRaises(ValueError):
                summarize([{"seconds": 10, "following": [neg_pt]}])

        # Start timestamp mismatch
        with self.assertRaises(ValueError):
            summarize([_issue(100, [(105, 0, 0)])])
        with self.assertRaises(ValueError):
            summarize([_issue(100, [(95, 0, 0), (100, 0, 0)])])

        # total < live at start, inside window, and even past horizon
        for bad_case in (
            _issue(100, [(100, 2, 1)]),
            _issue(100, [(100, 0, 0), (110, 2, 1)]),
            _issue(100, [(100, 0, 0), (140, 0, 0), (150, 2, 1)]),
        ):
            with self.subTest(total_lt_live=bad_case), self.assertRaises(ValueError):
                summarize([bad_case], horizon=40)

        # Non-strictly-increasing timestamps (duplicate or decreasing), including past horizon
        for bad_time_case in (
            _issue(100, [(100, 0, 0), (100, 0, 1)]),
            _issue(100, [(100, 0, 0), (110, 0, 1), (110, 1, 1)]),
            _issue(100, [(100, 0, 0), (110, 0, 1), (109, 1, 1)]),
            _issue(100, [(100, 0, 0), (145, 0, 0), (145, 1, 1)]),
            _issue(100, [(100, 0, 0), (145, 0, 0), (142, 1, 1)]),
        ):
            with self.subTest(non_increasing=bad_time_case), self.assertRaises(ValueError):
                summarize([bad_time_case], horizon=40)


if __name__ == "__main__":
    unittest.main()

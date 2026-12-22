"""Offline unit tests for tools.net_housing_audit."""

from __future__ import annotations

import unittest

from tools import net_housing_audit as audit


def _row(seconds: int, seat: int = 1, **over: int) -> dict[str, int]:
    row = {
        'seat': seat, 'seconds': seconds, 'headroom': 5, 'cap_left': 50,
        'queued': 1, 'houses': 2, 'total': 2, 'wood': 100, 'can': 1,
        'attempts': 0, 'failures': 0, 'denied': 0,
    }
    row.update(over)
    return row


class StateTests(unittest.TestCase):
    def test_states_are_mutually_exclusive(self) -> None:
        self.assertEqual(audit.state(_row(0, headroom=0, cap_left=0)), 'pop_cap')
        self.assertEqual(audit.state(_row(0, headroom=-3, cap_left=-1)), 'pop_cap')
        self.assertEqual(audit.state(_row(0, headroom=0, cap_left=1)), 'housing_short')
        self.assertEqual(audit.state(_row(0, headroom=-2, cap_left=5)), 'housing_short')
        self.assertEqual(audit.state(_row(0, headroom=2, queued=2)), 'queue_risk')
        self.assertEqual(audit.state(_row(0, headroom=3, queued=2)), 'clear')
        self.assertEqual(audit.state(_row(0, headroom=1, queued=0)), 'clear')
        self.assertEqual(audit.state(_row(0, headroom=2, queued=5, cap_left=0)), 'pop_cap')


class SummarizeTests(unittest.TestCase):
    def test_empty_and_single_sample(self) -> None:
        self.assertEqual(audit.summarize([]), [])
        (out,) = audit.summarize([_row(10, headroom=0, attempts=4, failures=2, denied=1)])
        self.assertEqual(tuple(out), audit.OUTPUT_FIELDS)
        self.assertEqual(out['samples'], 1)
        self.assertEqual(out['span_seconds'], 0)
        self.assertEqual(out['observed_seconds'], 0)
        self.assertEqual(out['housing_short_seconds'], 0)
        self.assertEqual(out['attempts'], 0)
        self.assertIsNone(out['longest_short_start'])

    def test_left_endpoint_only_and_states(self) -> None:
        rows = [
            _row(0),                                    # clear
            _row(1, headroom=1, queued=1),              # queue_risk
            _row(2, headroom=0, cap_left=4),            # housing_short
            _row(3, headroom=0, cap_left=0),            # pop_cap
            _row(4, headroom=0, cap_left=0),            # last: not counted
        ]
        (out,) = audit.summarize(rows)
        self.assertEqual(out['observed_seconds'], 4)
        self.assertEqual(out['span_seconds'], 4)
        self.assertEqual(out['missing_seconds'], 0)
        self.assertEqual(
            [out[f'{k}_seconds'] for k in audit.STATES], [1, 1, 1, 1])
        self.assertEqual(out['can_build_seconds'], 4)

    def test_gap_is_missing_not_interpolated_and_breaks_streak(self) -> None:
        rows = [
            _row(10, headroom=0), _row(11, headroom=0),
            _row(14, headroom=0),                        # 3 second gap from 11
            _row(15, headroom=0), _row(16, headroom=0), _row(17, headroom=5),
        ]
        (out,) = audit.summarize(rows)
        self.assertEqual(out['observed_seconds'], 4)    # 10, 14, 15, 16
        self.assertEqual(out['missing_seconds'], 3)
        self.assertEqual(out['gaps'], 1)
        self.assertEqual(out['observed_seconds'] + out['missing_seconds'], out['span_seconds'])
        self.assertEqual(out['housing_short_seconds'], 4)
        self.assertEqual(out['longest_short_seconds'], 3)
        self.assertEqual(out['longest_short_start'], 14)

    def test_longest_streak_building_and_can_split(self) -> None:
        rows = [
            _row(0, headroom=0, can=0),
            _row(1, headroom=0, total=3),
            _row(2, headroom=4),                         # breaks
            _row(3, headroom=0, total=3, can=0),
            _row(4, headroom=-1, total=3),
            _row(5, headroom=0),
            _row(6, headroom=0, cap_left=0),             # pop_cap breaks
            _row(7, headroom=0),
            _row(8),
        ]
        (out,) = audit.summarize(rows)
        self.assertEqual(out['housing_short_seconds'], 6)
        self.assertEqual(out['short_building_seconds'], 3)
        self.assertEqual(out['short_can_build_seconds'], 4)
        self.assertEqual(out['short_cannot_build_seconds'], 2)
        self.assertEqual(out['longest_short_seconds'], 3)
        self.assertEqual(out['longest_short_start'], 3)
        self.assertEqual(out['longest_short_building_seconds'], 2)
        self.assertEqual(out['cannot_build_seconds'], 2)
        self.assertEqual(out['pop_cap_seconds'], 1)

    def test_tie_keeps_earliest_streak(self) -> None:
        rows = [_row(0, headroom=0), _row(1), _row(2, headroom=0, total=3), _row(3)]
        (out,) = audit.summarize(rows)
        self.assertEqual(out['longest_short_seconds'], 1)
        self.assertEqual(out['longest_short_start'], 0)
        self.assertEqual(out['longest_short_building_seconds'], 0)

    def test_counter_deltas_and_gap_share(self) -> None:
        rows = [
            _row(0, attempts=5, failures=3, denied=1),   # baseline, not counted
            _row(1, attempts=6, failures=3, denied=1),
            _row(2, attempts=6, failures=4, denied=1),   # failure resolves later
            _row(6, attempts=9, failures=6, denied=3),   # gap
        ]
        (out,) = audit.summarize(rows)
        self.assertEqual((out['attempts'], out['failures'], out['denied']), (4, 3, 2))
        self.assertEqual(out['other_failures'], 1)
        self.assertEqual((out['gap_attempts'], out['gap_failures'], out['gap_denied']), (3, 2, 2))

    def test_interleaved_seats_sorted_and_independent(self) -> None:
        rows = [
            _row(5, seat=3, headroom=0), _row(0, seat=1),
            _row(6, seat=3, headroom=0), _row(1, seat=1, headroom=0),
            _row(7, seat=3, attempts=2, failures=1), _row(2, seat=1),
        ]
        out = audit.summarize(rows)
        self.assertEqual([o['seat'] for o in out], [1, 3])
        self.assertEqual(out[0]['housing_short_seconds'], 1)
        self.assertEqual(out[0]['first_seconds'], 0)
        self.assertEqual(out[1]['housing_short_seconds'], 2)
        self.assertEqual(out[1]['longest_short_start'], 5)
        self.assertEqual(out[1]['attempts'], 2)
        self.assertEqual(out[1]['other_failures'], 1)
        self.assertEqual(out[0]['attempts'], 0)

    def test_extra_keys_ignored_and_input_untouched(self) -> None:
        rows = [_row(0, extra=9), _row(1)]
        before = [dict(r) for r in rows]
        audit.summarize(rows)
        self.assertEqual(rows, before)


class RejectTests(unittest.TestCase):
    def _bad(self, rows: object, exc: type[Exception] = ValueError) -> None:
        with self.assertRaises(exc):
            audit.summarize(rows)  # type: ignore[arg-type]

    def test_structure(self) -> None:
        self._bad({'seat': 1}, TypeError)
        self._bad('rows', TypeError)
        self._bad(iter([_row(0)]), TypeError)
        self._bad([_row(0), 7], TypeError)

    def test_missing_bool_and_type(self) -> None:
        for key in audit.INPUT_FIELDS:
            row = _row(0)
            del row[key]
            self._bad([row])
            flag = _row(0)
            flag[key] = True
            self._bad([flag])
            bad = _row(0)
            bad[key] = 1.0  # type: ignore[assignment]
            self._bad([bad])

    def test_ranges(self) -> None:
        self._bad([_row(0, seat=0)])
        self._bad([_row(0, seat=9)])
        for key in audit.NON_NEGATIVE:
            row = _row(0)
            row[key] = -1
            self._bad([row])
        self._bad([_row(0, can=2)])
        self._bad([_row(0, houses=3, total=2)])
        self._bad([_row(0, attempts=1, failures=2)])
        self._bad([_row(0, attempts=2, failures=1, denied=2)])

    def test_negative_headroom_allowed(self) -> None:
        (out,) = audit.summarize([_row(0, headroom=-4, cap_left=-2), _row(1)])
        self.assertEqual(out['pop_cap_seconds'], 1)

    def test_backwards_counters(self) -> None:
        for key in audit.COUNTERS:
            hi = dict(attempts=3, failures=2, denied=1)
            lo = dict(hi)
            lo[key] -= 1
            self._bad([_row(0, **hi), _row(1, **lo)])

    def test_order_within_seat(self) -> None:
        self._bad([_row(5), _row(5)])
        self._bad([_row(5), _row(4)])
        self._bad([_row(5, seat=2), _row(1, seat=1), _row(3, seat=2)])
        audit.summarize([_row(5, seat=2), _row(1, seat=1), _row(6, seat=2)])


if __name__ == '__main__':
    unittest.main()

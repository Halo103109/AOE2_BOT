"""Synthetic unit tests for tools.net_branch_value."""

from copy import deepcopy
import unittest

from tools.net_branch_value import evaluate

STATE = ("exchange", "balance", "villagers", "produced_villagers")


def seat(team, hp=0, loss=0, stock=0, alive=0, made=0):
    return dict(team=team, hp_value=hp, loss_value=loss, stock=(stock, 0, 0, 0), pop=alive,
                produced={"villager": made}, lost={}, alive={"villager": alive, "house": 2})


def report(status="timeout", winners=(), time=300.0, **own):
    """Seats 1 and 2 against seat 3; keyword arguments describe seat 1."""
    return dict(status=status, winners=list(winners), time=time, seed=7, players={
        "1": seat(1, **own), "2": seat(1, hp=50, loss=10, alive=30, made=40),
        "3": seat(2, hp=60, loss=100, alive=9, made=9)})


class EvaluateTest(unittest.TestCase):
    def test_differences_are_skirm_minus_bow(self):
        bow = report(hp=100, loss=30, stock=20, alive=12, made=10)
        skirm = report(hp=90, loss=10, stock=50, alive=11, made=8)
        skirm["players"]["3"]["loss_value"] = 160
        before = deepcopy((bow, skirm))
        self.assertEqual(evaluate(bow, skirm, slot=1), dict(
            comparable=True, exchange=40.0, balance=10.0, villagers=-1,
            produced_villagers=-2, win_delta=None))
        self.assertEqual((bow, skirm), before)
        mate, enemy = evaluate(bow, skirm, slot=2), evaluate(bow, skirm, slot=3)
        self.assertEqual((mate["exchange"], mate["villagers"]), (40.0, 0))
        self.assertEqual((enemy["exchange"], enemy["balance"]), (-80.0, -20.0))

    def test_missing_villager_count_is_zero(self):
        bow, skirm = report(alive=4, made=3), report()
        skirm["players"]["1"].update(alive={}, produced={})
        got = evaluate(bow, skirm, slot=1)
        self.assertEqual((got["villagers"], got["produced_villagers"]), (-4, -3))

    def test_early_finish_hides_state_differences(self):
        full, won, drawn = report(), report("win", (1, 2), 200), report("draw", time=250)
        lost = report("win", (3,), 280)
        for bow, skirm, win_delta in ((full, won, None), (won, full, None), (drawn, full, None),
                                      (lost, won, 1.0), (won, drawn, -0.5)):
            got = evaluate(bow, skirm, slot=1)
            self.assertIs(got["comparable"], False)
            self.assertEqual([got[name] for name in STATE], [None] * 4)
            self.assertEqual(got["win_delta"], win_delta)

    def test_same_time_finish_stays_comparable(self):
        won, lost = report("win", (1, 2), hp=8), report("win", (3,))
        got = evaluate(lost, won, slot=1)
        self.assertEqual((got["comparable"], got["balance"], got["win_delta"]), (True, 4.0, 1.0))
        self.assertEqual(evaluate(lost, won, slot=3)["win_delta"], -1.0)
        got = evaluate(report(), won, slot=1)
        self.assertEqual((got["comparable"], got["win_delta"]), (True, None))


class RejectTest(unittest.TestCase):
    def bad(self, other, slot=1):
        for pair in ((report(), other), (other, report())):
            with self.assertRaises(ValueError):
                evaluate(*pair, slot=slot)

    def test_unexplained_time_gap(self):
        self.bad(report(time=299))
        self.bad(report("win", (1, 2), 301))  # the timeout branch stopped first

    def test_mismatched_pair(self):
        self.bad(dict(report(), seed=8))
        extra, moved = report(), report()
        extra["players"]["4"] = seat(2)
        moved["players"]["2"]["team"] = 2
        self.bad(extra)
        self.bad(moved)

    def test_invalid_reports(self):
        for field, values in (("seed", (None, True, -1, 7.0)),
                              ("time", (None, True, -1, float("nan"), "300")),
                              ("status", ("running",)), ("winners", ([1, 2],))):
            for value in values:
                with self.subTest(field=field, value=value):
                    self.bad(dict(report(), **{field: value}))
        for alive in (None, [], {"villager": -1}, {"villager": True}, {1: 2}):
            other = report()
            other["players"]["3"]["alive"] = alive
            with self.subTest(alive=alive):
                self.bad(other)
        self.bad(report(), slot=4)
        self.bad(report(), slot=True)
        self.bad([])

    def test_overflowing_difference(self):
        bow, skirm = report(loss=1.7e308), report()
        bow["players"]["3"]["loss_value"] = 0
        skirm["players"]["3"]["loss_value"] = 1.7e308
        for row in (bow, skirm):
            del row["players"]["2"]
        with self.assertRaises(ValueError):
            evaluate(bow, skirm, slot=1)


if __name__ == "__main__":
    unittest.main()

import json
import unittest

from tools.net_closure_pair import NOTE, summarize


def rep(status="win", time=100, seats=2, built=None, produced=None, **extra):
    bmap, pmap = built or {}, produced or {}
    players = {str(i): dict(built=bmap.get(i, {}), produced=pmap.get(i, {}), team=(i - 1) % 2)
               for i in range(1, seats + 1)}
    return dict(status=status, time=time, players=players, winners=[1], **extra)


def row(mode, seed, slot, base, extra, **more):
    return dict(mode=mode, seed=seed, slot=slot, base=base, extra=extra, **more)


class NetClosurePairTest(unittest.TestCase):
    def test_modes_closure_coverage_and_medians(self):
        rows = [
            row("1v1", 7, 1,
                rep("win", 2400, 2, {1: {"workshop": 1}, 2: {"workshop": 2}}, {2: {"capped_ram": 1}}),
                rep("draw", 2100.5, 2, {1: {"workshop": 0}}, {1: {"ram": 0, "trebuchet": 2}}), map="open"),
            row("1v1", 7, 2, rep("win", 1800, 2, {}, {1: {"ram": 1, "siege_ram": 2}}),
                rep("timeout", 7200, 2, {2: {"workshop": 1}}, {2: {"siege_ram": 1}})),
            row("1v1", 9, 1, rep("timeout", 7200, 2, {1: {"workshop": 1}}, {}), rep("win", 1500.5, 2)),
            row("1v1", 9, 2, rep("timeout", 7200), rep("timeout", 7200)),
            row("2v2", 0, 4, rep("timeout", 7200, 4, {3: {"workshop": 1}}, {2: {"ram": 3}}),
                rep("win", 3000, 4, {}, {4: {"capped_ram": 1}}), extra_tag="ok"),
        ]
        got = summarize(rows)
        json.dumps(got, allow_nan=False)
        self.assertEqual(list(got), ["1v1", "2v2"])
        self.assertEqual(got["1v1"], {
            "seeds": 2, "pairs": 4, "both_closed": 1, "both_timeout": 1,
            "base_only_closed": 1, "extra_only_closed": 1, "note": NOTE,
            "arms": {
                "base": {"workshop_games": 2, "ram_games": 2, "closed_games": 2, "median_close_s": 2100.0},
                "extra": {"workshop_games": 1, "ram_games": 1, "closed_games": 2, "median_close_s": 1800.5},
            },
        })
        self.assertEqual(got["2v2"], {
            "seeds": 1, "pairs": 1, "both_closed": 0, "both_timeout": 0,
            "base_only_closed": 0, "extra_only_closed": 1, "note": NOTE,
            "arms": {
                "base": {"workshop_games": 1, "ram_games": 1, "closed_games": 0, "median_close_s": None},
                "extra": {"workshop_games": 0, "ram_games": 1, "closed_games": 1, "median_close_s": 3000.0},
            },
        })
        for stats in got.values():
            self.assertNotIn("win_rate", stats)
            self.assertIn("coverage", stats["note"].lower())

    def test_single_mode_only_returns_present_mode(self):
        got = summarize([row("2v2", 7, 1, rep("draw", 900, 4), rep("win", 1200, 4))])
        self.assertEqual(list(got), ["2v2"])
        self.assertEqual(got["2v2"]["both_closed"], 1)

    def test_validation_rejects_bad_rows(self):
        ok, base2, base4 = row("1v1", 1, 1, rep(), rep("timeout", 200)), rep(), rep(seats=4)
        bad_key = {**rep(), "players": {"01": {"built": {}, "produced": {}}, "2": {"built": {}, "produced": {}}}}
        int_key = {**rep(), "players": {1: {"built": {}, "produced": {}}, 2: {"built": {}, "produced": {}}}}
        no_built = rep()
        del no_built["players"]["1"]["built"]
        bad_rows = [
            row("3v3", 1, 1, base2, base2), row("1v1", -1, 1, base2, base2), row("1v1", True, 1, base2, base2),
            row("1v1", 1, 0, base2, base2), row("1v1", 1, 3, base2, base2), row("2v2", 1, 5, base4, base4),
            row("1v1", 1, True, base2, base2), row("1v1", 1, 1, rep("loss"), base2),
            row("1v1", 1, 1, rep(time=0), base2), row("1v1", 1, 1, rep(time=-5.0), base2),
            row("1v1", 1, 1, rep(time=float("nan")), base2), row("1v1", 1, 1, rep(time=float("inf")), base2),
            row("1v1", 1, 1, rep(time=10**400), base2), row("1v1", 1, 1, rep(time=True), base2),
            row("1v1", 1, 1, base4, base2), row("2v2", 1, 1, base4, base2), row("1v1", 1, 1, bad_key, base2),
            row("1v1", 1, 1, int_key, base2), row("1v1", 1, 1, no_built, base2),
            row("1v1", 1, 1, rep(built={1: {"workshop": -1}}), base2), row("1v1", 1, 1, rep(built={1: {"workshop": True}}), base2),
            row("1v1", 1, 1, rep(produced={1: {"ram": float("inf")}}), base2),
            row("1v1", 1, 1, rep(built={1: {"": 1}}), base2), row("1v1", 1, 1, rep(built={1: {1: 1}}), base2),
        ]
        for case in [[], {}, ["x"], [ok, ok], *([item] for item in bad_rows)]:
            with self.assertRaises(ValueError):
                summarize(case)

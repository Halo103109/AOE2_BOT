"""Offline unit tests for training.apprentice.reflection."""
from __future__ import annotations

from copy import deepcopy
import json
import unittest

from training.apprentice import reflection


def _run(steps=3, *, topic="cavalry", group="g1", end_tick=120):
    trace = [dict(topic=topic, group=group, x={"hp": 100 - i * 5, "dist": 200 + i},
                  legal=["keep", "guard", "withdraw"]) for i in range(steps)]
    decisions = [(i * 12, "guard" if i else "withdraw", i == 0) for i in range(steps)]
    report = dict(outcome={"hp": 85.0, "dealt": 20, "dead": 0}, issued=int(steps > 0),
                  decisions=decisions, tick=end_tick, commands_sha256="aa", features_sha256="bb")
    return trace, report


class ReflectionCompareTest(unittest.TestCase):
    def _check(self, lt, rt, lr, rr, **expected):
        got, rev = reflection.compare(lt, rt, lr, rr), reflection.compare(rt, lt, rr, lr)
        self.assertEqual(json.loads(json.dumps(got, allow_nan=False)), got)
        for k, v in expected.items():
            self.assertEqual(got[k], v, k)
        for k in ("equal", "first_tick", "kind", "features", "outcomes"):
            self.assertEqual(got[k], rev[k], k)

    def test_identical_and_ignores_random_ids(self):
        lt, lr = _run(group="arena:left")
        rt, rr = _run(group="arena:right")
        rr["decisions"] = [list(d) for d in rr["decisions"]]
        rr["outcome"]["hp"] = 85
        rr.update(commands_sha256="11", features_sha256="22", run_id="rnd")
        before = deepcopy((lt, rt, lr, rr))
        self._check(lt, rt, lr, rr, equal=True, first_tick=None, kind=None, features=[], outcomes=[])
        self.assertEqual((lt, rt, lr, rr), before)

    def test_outcome_and_duration_only(self):
        lt, lr = _run()
        rt, rr = _run()
        rr["outcome"].update(hp=70.5, dealt=30)
        self._check(lt, rt, lr, rr, equal=False, first_tick=120, kind="outcome", features=[], outcomes=["dealt", "hp"])
        rr["tick"] = 96
        self._check(lt, rt, lr, rr, equal=False, first_tick=96, kind="duration", features=[], outcomes=["dealt", "hp"])

    def test_command_legal_and_tick_differences(self):
        lt, lr = _run()
        for kind, tick, edit in [
            ("decision", 12, lambda t, r: r["decisions"].__setitem__(1, (12, "keep", False))),
            ("issued", 12, lambda t, r: (r["decisions"].__setitem__(1, (12, "guard", True)), r.__setitem__("issued", 2))),
            ("legal", 24, lambda t, r: t[2].__setitem__("legal", ["guard", "keep", "withdraw"])),
            ("legal", 24, lambda t, r: t[2].__setitem__("legal", ["keep", "guard"])),
            ("tick", 24, lambda t, r: r["decisions"].__setitem__(2, (30, "guard", False))),
        ]:
            rt, rr = _run()
            edit(rt, rr)
            self._check(lt, rt, lr, rr, equal=False, first_tick=tick, kind=kind, features=[], outcomes=[])

    def test_different_lengths_prefix_is_not_equal(self):
        lt, lr = _run(steps=2)
        rt, rr = _run(steps=3)
        self._check(lt, rt, lr, rr, equal=False, first_tick=24, kind="length", features=[], outcomes=[])

    def test_first_observation_difference_at_opening_and_midgame(self):
        lt, lr = _run()
        rt, rr = _run()
        rt[0]["x"]["dist"] = 199
        self._check(lt, rt, lr, rr, equal=False, first_tick=0, kind="observation", features=["dist"], outcomes=[])
        rt, rr = _run()
        rt[1]["x"].update(hp=90, dist=205)
        rt[2]["x"]["hp"], rr["decisions"][2], rr["outcome"]["dead"] = 50, (24, "keep", False), 1
        self._check(lt, rt, lr, rr, equal=False, first_tick=12, kind="observation", features=["dist", "hp"], outcomes=["dead"])

    def test_rejects_null_malformed_and_misaligned_inputs(self):
        lt, lr = _run()
        for args in [(None, lt, lr, lr), ([], lt, lr, lr), (lt, lt, None, lr), (lt[:2], lt, lr, lr),
                     (lt, _run(topic="siege")[0], lr, _run(topic="siege")[1])]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                reflection.compare(*args)
        edits = [
            lambda t, r: t[0].__setitem__("label", "guard"), lambda t, r: t[1].__setitem__("topic", "siege"),
            lambda t, r: t[1].__setitem__("group", "g2"), lambda t, r: t[0].__setitem__("group", "bad\nid"),
            lambda t, r: t[0]["x"].__setitem__("hp", True), lambda t, r: t[0]["x"].__setitem__("extra", 1),
            lambda t, r: t[0].__setitem__("legal", ["guard", "guard"]), lambda t, r: t[0].__setitem__("legal", [[]]),
            lambda t, r: r.__setitem__("tick", -1), lambda t, r: r.__setitem__("issued", 9),
            lambda t, r: r["decisions"].__setitem__(1, (0, "guard", False)),
            lambda t, r: r["decisions"].__setitem__(2, (130, "guard", False)),
            lambda t, r: r["decisions"].__setitem__(1, (12, "attack", False)),
            lambda t, r: r["decisions"].__setitem__(1, (12, "guard", 1)),
            lambda t, r: r["outcome"].__setitem__("hp", float("nan")), lambda t, r: r["outcome"].__setitem__("hp", float("inf")),
            lambda t, r: r["outcome"].__setitem__("dead", False), lambda t, r: r["outcome"].__setitem__("extra", 0),
        ]
        for idx, edit in enumerate(edits):
            rt, rr = _run()
            edit(rt, rr)
            with self.subTest(case=idx), self.assertRaises(ValueError):
                reflection.compare(lt, rt, lr, rr)

"""Synthetic unit tests for tools.net_eco_gate."""

from __future__ import annotations

import copy
import unittest

from tools.net_eco_gate import evaluate
from tools.net_eco_pairs import summarize

PAIRS = (("D", "B"), ("D", "C"), ("D2", "B"), ("D2", "C"))


def _stat(control: float, delta: float, lo: float | None = None, hi: float | None = None) -> dict[str, float]:
    return {"control": control, "mean": control + delta, "delta": delta,
            "lo": delta - 1.0 if lo is None else lo, "hi": delta + 1.0 if hi is None else hi}


def _passing() -> dict[str, dict[str, dict[str, object]]]:
    m20 = {"military": _stat(14.0, 0.0), "no_army": _stat(0.05, 0.0), "feudal_capped_s": _stat(680.0, 0.0)}
    m25 = {"delivered": _stat(7000.0, 210.0, 50.0, 370.0), "villagers": _stat(36.0, 0.0),
           "idle_need_s": _stat(25.0, 0.0), "castle": _stat(0.7, 0.0)}
    return {f"{t}-{b}": {"20": {"baseline": b, "treatment": t, "metrics": copy.deepcopy(m20)},
                         "25": {"baseline": b, "treatment": t, "metrics": copy.deepcopy(m25)}} for t, b in PAIRS}


def _flags(got: dict[str, object]) -> tuple[object, ...]:
    return tuple(got[k] for k in ("beats_rule", "reinforcement_gain", "replicated", "safe", "eligible"))


class NetEcoGateTests(unittest.TestCase):
    def test_passes_with_real_summarize_and_is_pure(self) -> None:
        m20 = {"military": 14, "no_army": 0, "feudal_capped_s": 680.0, "food": 1000.0}
        m25 = {"delivered": 7000.0, "villagers": 36, "idle_need_s": 25.0, "castle": 1, "wood": 900.0}
        r20 = [{"seed": s, "slot": 1, "arm": a, "metrics": m20} for s in (1, 2) for a in ("B", "C", "D", "D2")]
        r25 = [{"seed": s, "slot": 1, "arm": a, "metrics": {**m25, "delivered": 7250.0 if a in ("D", "D2") else 7000.0}}
               for s in (1, 2) for a in ("B", "C", "D", "D2")]
        comp = {f"{t}-{b}": {"20": summarize(r20, baseline=b, treatment=t, draws=40),
                             "25": summarize(r25, baseline=b, treatment=t, draws=40)} for t, b in PAIRS}
        comp["D-A"] = {"25": {"baseline": "A", "treatment": "D", "metrics": {}}}
        before = copy.deepcopy(comp)
        self.assertEqual(evaluate(comp), {"beats_rule": True, "reinforcement_gain": True,
                                          "replicated": True, "safe": True, "eligible": True, "issues": []})
        self.assertEqual(comp, before)

    def test_exact_boundaries_pass_and_d2_without_20m_passes(self) -> None:
        comp = _passing()
        comp["D-B"]["25"]["metrics"]["delivered"] = _stat(70.0, 1.4, 0.01, 2.0)
        comp["D-C"]["25"]["metrics"]["delivered"] = _stat(7000.0, 5.0, 0.001, 10.0)
        for pair in ("D-B", "D-C"):
            comp[pair]["20"]["metrics"].update(military=_stat(14.0, -1.5), no_army=_stat(0.05, 0.02), feudal_capped_s=_stat(680.0, 20.0))
            comp[pair]["25"]["metrics"].update(villagers=_stat(36.0, -1.0), idle_need_s=_stat(25.0, 15.0), castle=_stat(0.7, -0.10))
        del comp["D2-B"]["20"], comp["D2-C"]["20"]
        self.assertTrue(evaluate(comp)["eligible"])

    def test_primary_gate_hierarchy_and_replication(self) -> None:
        for stat in (_stat(7000.0, 139.9, 50.0, 200.0), _stat(7000.0, 210.0, 0.0, 400.0), _stat(0.0, 10.0, 1.0, 20.0)):
            comp = _passing()
            comp["D-B"]["25"]["metrics"]["delivered"] = stat
            got = evaluate(comp)
            self.assertEqual(_flags(got), (False, False, True, True, False))
            self.assertTrue(got["issues"])
        comp = _passing()
        comp["D-C"]["25"]["metrics"]["delivered"] = _stat(7000.0, 100.0, 0.0, 200.0)
        self.assertEqual(_flags(evaluate(comp)), (True, False, True, True, False))
        for pair in ("D2-B", "D2-C"):
            for delta in (0.0, -1.0):
                comp = _passing()
                comp[pair]["25"]["metrics"]["delivered"] = _stat(7000.0, delta, -5.0, 5.0)
                self.assertEqual(_flags(evaluate(comp)), (True, True, False, True, False))

    def test_safety_violations_fail_on_either_control(self) -> None:
        breaches = (("20", "military", -1.51), ("20", "no_army", 0.0201), ("20", "feudal_capped_s", 20.01),
                    ("25", "villagers", -1.01), ("25", "idle_need_s", 15.01), ("25", "castle", -0.1001))
        for pair in ("D-B", "D-C"):
            for h, m, delta in breaches:
                with self.subTest(pair=pair, h=h, m=m):
                    comp = _passing()
                    comp[pair][h]["metrics"][m] = _stat(10.0, delta)
                    self.assertEqual(_flags(evaluate(comp)), (True, True, True, False, False))

    def test_rejects_missing_metrics_wrong_labels_and_non_finite_values(self) -> None:
        cases = [
            lambda c: None, *(lambda c, p=p: (c.pop(p), c)[1] for p in ("D-B", "D-C", "D2-B", "D2-C")),
            *(lambda c, p=p, h=h: (c[p].pop(h), c)[1] for p, h in (("D-B", "20"), ("D-C", "25"), ("D2-B", "25"))),
            *(lambda c, p=p, h=h, m=m: (c[p][h]["metrics"].pop(m), c)[1]
              for p, h, m in (("D-B", "20", "military"), ("D-C", "25", "castle"), ("D2-B", "25", "delivered"))),
            *(lambda c, p=p, h=h: (c[p][h].update(baseline=c[p][h]["treatment"], treatment=c[p][h]["baseline"]), c)[1]
              for p, h in (("D-B", "20"), ("D-C", "25"), ("D2-B", "20"), ("D2-C", "25"))),
            *(lambda c, v=v: (c["D-B"]["25"]["metrics"]["delivered"].__setitem__("hi", v), c)[1]
              for v in (float("nan"), float("inf"), float("-inf"), True, "1", None, 10**400)),
            lambda c: (c["D-B"]["25"]["metrics"]["delivered"].pop("lo"), c)[1],
        ]
        for idx, mutate in enumerate(cases):
            with self.subTest(case=idx), self.assertRaises(ValueError):
                evaluate(mutate(_passing()))


if __name__ == "__main__":
    unittest.main()

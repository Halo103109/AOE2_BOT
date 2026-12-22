"""Synthetic unit tests for tools.net_eco_demand."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

from tools.net_eco_demand import Demand

UNITS = frozenset({"archer", "skirmisher", "spearman", "scout"})
_u = lambda kind, finished=True, queue=(): SimpleNamespace(kind=kind, finished=finished, queue=queue)
_v = lambda owner, *own: SimpleNamespace(owner=owner, own=own)
_o = lambda actor, verb, item="": SimpleNamespace(actor=actor, verb=verb, item=item)


def _want(obs=0.0, tgt=0.0, met=0.0, idle=0.0, att=0, acc=0, rej=0) -> dict[str, float | int]:
    return {"observed_s": obs, "target_s": tgt, "met_s": met, "unmet_idle_s": idle,
            "train_attempts": att, "train_accepted": acc, "train_rejected": rej}


class NetEcoDemandTests(unittest.TestCase):
    def test_empty_and_zero_target(self) -> None:
        m = Demand()
        snap = m.report()
        self.assertEqual(snap, _want())
        self.assertTrue(all(type(v) in (int, float) for v in snap.values()))
        snap["target_s"] = 99.0
        self.assertEqual(m.report()["target_s"], 0.0)
        tc = _u("town_center", queue=("villager", "feudal"))
        m.sample(_v(1, _u("villager"), tc), 0, UNITS,
                 [_o(1, "train", "villager"), _o(2, "train", "archer")], [(1, 1, ""), (1, 2, "")])
        self.assertEqual(m.report(), _want(3.0, 0.0, 0.0, 0.0, 1, 1, 0))

    def test_non_military_queue_empty_field_and_unfinished(self) -> None:
        m = Demand()
        own = (_u("villager"), _u("town_center", queue=("villager", "feudal")),
               _u("range", False, ("archer",)), _u("archer", False))
        m.sample(_v(1, *own), 4, UNITS,
                 [_o(1, "train", "villager"), _o(2, "build", "archer")], [(1, 1, ""), (1, 2, "")])
        self.assertEqual(m.report(), _want(3.0, 3.0, 0.0, 3.0))

    def test_transitions_rejections_and_same_actor_sequence(self) -> None:
        m = Demand()
        m.sample(_v(2, _u("range")), 3, UNITS,
                 [_o(10, "rally"), _o(10, "train", "archer")], [(2, 10, ""), (2, 10, "cost")])
        m.sample(_v(2, _u("range", queue=("archer",))), 3, UNITS, [], [])
        m.sample(_v(2, _u("range"), _u("range")), 3, UNITS,
                 [_o(10, "train", "archer"), _o(11, "train", "skirmisher")],
                 [(2, 10, None), (2, 11, "pop")])
        m.sample(_v(2, _u("archer"), _u("spearman"), _u("range")), 3, UNITS,
                 [_o(10, "train", "archer")], [(2, 10, "")], seconds=1.5)
        m.sample(_v(2, _u("archer"), _u("scout"), _u("range", queue=("archer",))), 3, UNITS, [], [])
        self.assertEqual(m.report(), _want(13.5, 13.5, 4.5, 3.0, 4, 2, 2))

    def test_other_seat_receipts_and_arbitrary_seat_ids(self) -> None:
        m, m3 = Demand(), Demand()
        m.sample(_v(7, _u("range")), 2, UNITS, [_o(10, "train", "archer")],
                 [(2, 10, ""), (7, 10, "cost"), (8, 10, "")])
        m.sample(_v(7, _u("range")), 2, UNITS, [_o(10, "train", "archer")],
                 [(1, 10, ""), (3, 10, "pop")])
        m3.sample(_v(3, _u("archer"), _u("archer")), 2, UNITS, [], [(1, 10, ""), (2, 11, "cost")])
        self.assertEqual(m.report(), _want(6.0, 6.0, 0.0, 6.0, 2, 0, 1))
        self.assertEqual(m3.report(), _want(3.0, 3.0, 3.0, 0.0))

    def test_validation_and_seat_switch(self) -> None:
        m = Demand()
        for args in ((_v(1), -1, UNITS, [], [], 3), (_v(1), True, UNITS, [], [], 3),
                     (_v(1), 1, "archer", [], [], 3), (_v(1), 1, UNITS, [], [], 0),
                     (_v(1), 1, UNITS, [], [], float("nan")), (_v(1), 1, UNITS, [], [], True)):
            with self.assertRaises(ValueError):
                m.sample(*args)
        m.sample(_v(5), 0, UNITS, [], [])
        with self.assertRaises(ValueError):
            m.sample(_v(6), 0, UNITS, [], [])


if __name__ == "__main__":
    unittest.main()

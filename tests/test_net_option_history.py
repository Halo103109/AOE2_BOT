"""Synthetic unit tests for tools.net_option_history."""

from __future__ import annotations

import copy
import struct
import unittest

from tools import net_choice_facts, net_decode, net_dual_summary, net_dual_wire, net_per, net_wire
from tools.net_option_history import summarize

# scores[3] - scores[2] = x[7] - x[3] - 2 (-1 keep, 0 tie keep, +1 redirect).
ACTIVE_MODEL = {
    "w1": [[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]],
    "b1": [0, 0], "w2": [[0, 0], [0, 0], [1, 0], [0, 1]], "b2": [0, 0, 2, 0],
}
AUX_MODEL = {
    "w1": [[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
    "b1": [0, 0], "w2": [[1, 0], [0, 1], [1, 1], [2, 0]], "b2": [0, 0, 0, 0],
}
PROBE = list(net_per.PROBES[-1])


def _px(archer: int = 6, skirm: int = 1, foe_skirm: int = 4, castle: int = 0) -> list[int]:
    return [0, 1, archer, skirm, 0, 1, 3, foe_skirm, 0, 0, 0, 8 if castle else 0]


def _pack(kind: int, *, seat: int = 1, sec: int = 3, action: int = 0, **kw: object) -> bytes:
    x = list(kw.pop("x", PROBE if kind == 1 else _px()))
    scores = list(kw.pop("scores", net_decode.score(ACTIVE_MODEL, x)))
    base: dict[str, object] = (
        {"target": 0, "ack": 2, "first": -1, "win": -1, "old": -1, "want": -1, "changed": -1,
         "count": -1, "calls": 0, "changes": 0, "issued": 0, "issued_all": 0}
        if kind == 1 else
        {"target": 2 if seat != 2 else 3, "ack": 2, "first": 15, "win": 15, "old": 4, "want": 7,
         "changed": 1, "count": 0 if kind == 2 else 1, "calls": 1, "changes": 1,
         "issued": int(kind == 3), "issued_all": int(kind == 3)}
    )
    base.update(kw)
    legacy = struct.pack(
        "<33i", net_wire.HEAD, kind, seat, sec, base["target"], base["ack"], *x, *scores,
        base["first"], base["win"], base["old"], base["want"], base["changed"], base["count"],
        base["calls"], base["changes"], base["issued"], base["issued_all"], net_wire.TAIL,
    )
    raw = [90, 60, 45, 6, 7, 3, 18, x[2] if kind != 1 else 0, x[2] if kind != 1 else 0,
           x[3] if kind != 1 else 0, x[3] if kind != 1 else 0, 7, 0, action, 1]
    aux_x = [0] * 12 if kind == 1 else net_choice_facts.derive(x, raw)["x"]
    extra = struct.pack(
        "<34i", net_dual_wire.HEAD, *aux_x, *net_decode.score(AUX_MODEL, aux_x),
        2, *raw, net_dual_wire.TAIL,
    )
    return legacy + extra


class TestNetOptionHistory(unittest.TestCase):
    def test_valid_trace_divergences_same_second_and_repeated_orders(self) -> None:
        x_keep = _px(archer=4, skirm=1, foe_skirm=2)           # margin=-1, min valid counts
        x_tie = _px(archer=6, skirm=1, foe_skirm=3, castle=1)  # margin=0, tie in Castle age
        x_redir = _px(archer=6, skirm=1, foe_skirm=4)          # margin=+1
        blob = b"".join([
            _pack(1, seat=2, sec=3),
            # 1) action=0 ineligible; 2) action=0 keep + kind=3 count=1; 3) action=0 rank swap + kind=3
            _pack(2, seat=2, sec=600, action=0, x=x_redir, first=-1, win=-1, old=0, want=0,
                  changed=0, calls=1, changes=0, issued=0, issued_all=0),
            _pack(2, seat=2, sec=650, action=0, x=x_redir, first=15, win=15, old=4, want=4,
                  changed=0, calls=2, changes=0, issued=0, issued_all=0),
            _pack(3, seat=2, sec=650, action=0, x=x_redir, first=15, win=15, old=4, want=4,
                  changed=0, count=1, calls=2, changes=0, issued=0, issued_all=1),
            _pack(2, seat=2, sec=700, action=0, x=x_redir, first=15, win=12, old=4, want=7,
                  changed=1, calls=3, changes=1, issued=0, issued_all=1),
            _pack(3, seat=2, sec=700, action=0, x=x_redir, first=15, win=12, old=4, want=7,
                  changed=1, count=1, calls=3, changes=1, issued=1, issued_all=2),
            # 4) action=1 keep + kind=3; 5) action=1 tie, no kind=3
            _pack(2, seat=2, sec=800, action=1, x=x_keep, old=4, want=4,
                  changed=0, calls=4, changes=1, issued=1, issued_all=2),
            _pack(3, seat=2, sec=800, action=1, x=x_keep, old=4, want=4,
                  changed=0, count=1, calls=4, changes=1, issued=1, issued_all=3),
            _pack(2, seat=2, sec=850, action=1, x=x_tie, old=4, want=4,
                  changed=0, calls=5, changes=1, issued=1, issued_all=3),
            # 6-8) Same-second (900s) repeated calls: intent-only, executed, cancelled (count=0)
            _pack(2, seat=2, sec=900, action=2, x=x_redir, calls=6, changes=2, issued=1, issued_all=3),
            _pack(2, seat=2, sec=900, action=2, x=x_redir, calls=7, changes=3, issued=1, issued_all=3),
            _pack(3, seat=2, sec=900, action=2, x=x_redir, count=1, calls=7, changes=3, issued=2, issued_all=4),
            _pack(2, seat=2, sec=900, action=2, x=x_redir, calls=8, changes=4, issued=2, issued_all=4),
            _pack(3, seat=2, sec=900, action=3, x=x_redir, count=0, calls=8, changes=4, issued=2, issued_all=4),
            # 9) Repeated redirect later with next-second receipt
            _pack(2, seat=2, sec=945, action=2, x=x_redir, calls=9, changes=5, issued=2, issued_all=4),
            _pack(3, seat=2, sec=946, action=2, x=x_redir, count=1, calls=9, changes=5, issued=3, issued_all=5),
        ])
        net_dual_summary.summarize(blob, ACTIVE_MODEL, AUX_MODEL)
        got = summarize(iter(net_dual_wire.audit(blob, AUX_MODEL)))

        self.assertEqual(
            {k: got[k] for k in got if k != "records"},
            {"seat": 2, "decisions": 9, "order_frames": 6, "option_eligible": 6,
             "option_keep": 2, "option_redirect": 4, "no_option": 3,
             "diverges_from_always_redirect": 2, "other_rank_changes": 1,
             "other_rank_receipts": 1, "redirect_receipts": 2, "unconfirmed_redirects": 2},
        )
        self.assertEqual(got["records"], [
            {"calls": 4, "seconds": 800, "x": x_keep, "action": 1, "margin": -1,
             "advice": "keep", "redirect_receipts": 0, "outcome": "keep_receipt"},
            {"calls": 5, "seconds": 850, "x": x_tie, "action": 1, "margin": 0,
             "advice": "keep", "redirect_receipts": 0, "outcome": "unknown"},
            {"calls": 6, "seconds": 900, "x": x_redir, "action": 2, "margin": 1,
             "advice": "redirect", "redirect_receipts": 0, "outcome": "unknown"},
            {"calls": 7, "seconds": 900, "x": x_redir, "action": 2, "margin": 1,
             "advice": "redirect", "redirect_receipts": 1, "outcome": "receipt"},
            {"calls": 8, "seconds": 900, "x": x_redir, "action": 2, "margin": 1,
             "advice": "redirect", "redirect_receipts": 0, "outcome": "not_issued"},
            {"calls": 9, "seconds": 945, "x": x_redir, "action": 2, "margin": 1,
             "advice": "redirect", "redirect_receipts": 1, "outcome": "receipt"},
        ])

    def test_bootstrap_only_and_type_errors(self) -> None:
        got = summarize(net_dual_wire.audit(_pack(1, seat=4, sec=3), AUX_MODEL))
        self.assertEqual((got["seat"], got["decisions"], got["records"]), (4, 0, []))
        for bad in ("bad", b"", {}, 123, [123], [{"frame": "bad", "raw": [0] * 15}]):
            with self.assertRaises(TypeError):
                summarize(bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            summarize([])

    def test_forged_fields_and_duplicate_kind3_rejected(self) -> None:
        base_rows = net_dual_wire.audit(
            _pack(1, seat=1, sec=3)
            + _pack(2, seat=1, sec=900, action=2, x=_px(6, 1, 4), calls=1, changes=1)
            + _pack(3, seat=1, sec=900, action=2, x=_px(6, 1, 4), count=1, calls=1,
                    changes=1, issued=1, issued_all=1),
            AUX_MODEL,
        )

        def mutate(edit) -> list[dict[str, object]]:
            rows = copy.deepcopy(base_rows)
            edit(rows)
            return rows

        bad_cases = {
            "no_kind1": lambda r: r.pop(0),
            "second_kind1": lambda r: r.append(copy.deepcopy(r[0])),
            "mixed_seat": lambda r: r[1]["frame"].__setitem__("seat", 2),
            "sec_backwards": lambda r: r[2]["frame"].__setitem__("seconds", 899),
            "bad_action_code": lambda r: r[1]["raw"].__setitem__(13, 3),
            "opt_bad_old": lambda r: (r[1]["frame"].__setitem__("old", 38), r.pop()),
            "opt_bad_win": lambda r: (r[1]["frame"].__setitem__("win", 14), r.pop()),
            "opt_low_archer": lambda r: (r[1]["frame"]["x"].__setitem__(2, 3), r.pop()),
            "opt_ratio_eq_2x": lambda r: (
                r[1]["frame"]["x"].__setitem__(2, 4), r[1]["frame"]["x"].__setitem__(3, 2), r.pop()
            ),
            "opt_low_foe_skirm": lambda r: (r[1]["frame"]["x"].__setitem__(7, 1), r.pop()),
            "act2_tie_margin": lambda r: (r[1]["frame"]["scores"].__setitem__(3, 3), r.pop()),
            "act2_bad_want": lambda r: (r[1]["frame"].__setitem__("want", 4), r.pop()),
            "act1_pos_margin": lambda r: (
                r[1]["raw"].__setitem__(13, 1), r[1]["frame"].__setitem__("want", 4),
                r[1]["frame"].__setitem__("changed", 0), r[1]["frame"].__setitem__("changes", 0),
                r.pop(),
            ),
            "act0_fake_redirect": lambda r: (r[1]["raw"].__setitem__(13, 0), r.pop()),
            "dup_kind3_same_calls": lambda r: r.append(
                {**copy.deepcopy(r[2]), "frame": {**r[2]["frame"], "issued": 2, "issued_all": 2}}
            ),
            "k3_mismatch_want": lambda r: r[2]["frame"].__setitem__("want", 4),
            "k3_counter_tamper": lambda r: r[2]["frame"].__setitem__("issued", 0),
        }
        for name, edit in bad_cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                summarize(mutate(edit))
        with self.assertRaises(TypeError):
            summarize(mutate(lambda r: r[1]["frame"].__setitem__("changed", True)))


if __name__ == "__main__":
    unittest.main()

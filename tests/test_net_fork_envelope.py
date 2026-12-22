"""Unit tests for tools.net_fork_envelope."""

from __future__ import annotations

from copy import deepcopy
from enum import IntEnum
import random
import unittest

from tools import net_decode, net_fork
from tools.net_fork_envelope import summarize


class _IntTag(IntEnum):
    ZERO = 0


class _ListSub(list):
    pass


def _zero_model(h: int = 16, d: int = 12, out: int = 4) -> dict:
    return {
        "w1": [[0] * d for _ in range(h)],
        "b1": [0] * h,
        "w2": [[0] * h for _ in range(out)],
        "b2": [0] * out,
    }


def _reference_summary(model: dict, roster_stock: list[int], seconds: int) -> dict[str, int | str]:
    margins = []
    for headroom in range(16):
        for queue in range(16):
            x = net_fork.encode([*roster_stock, headroom, queue, seconds])
            scores = net_decode.score(model, x)
            margins.append(scores[3] - scores[2])
    switch_cells = sum(m > 0 for m in margins)
    ties = sum(m == 0 for m in margins)
    decision = "keep" if switch_cells == 0 else ("switch" if switch_cells == 256 else "depends")
    return {
        "cells": 256,
        "switch_cells": switch_cells,
        "ties": ties,
        "min_margin": min(margins),
        "max_margin": max(margins),
        "decision": decision,
    }


class NetForkEnvelopeTest(unittest.TestCase):
    def test_unknown_headroom_and_queue_individually_and_jointly(self) -> None:
        # Sensitive only to raw[9] (housing headroom): margin = x[9] - 8.
        headroom_model = _zero_model()
        headroom_model["w1"][0][9] = 1
        headroom_model["w2"][3][0] = 1
        headroom_model["b2"][3] = -8
        # Non-zero outputs 0 and 1 must not influence margin = scores[3] - scores[2].
        headroom_model["w2"][0][0] = 127
        headroom_model["w2"][1][0] = -127
        headroom_model["b2"][0] = 32767
        headroom_model["b2"][1] = -32767
        self.assertEqual(
            summarize(headroom_model, [0] * 9, 600),
            {
                "cells": 256,
                "switch_cells": 7 * 16,
                "ties": 16,
                "min_margin": -8,
                "max_margin": 7,
                "decision": "depends",
            },
        )

        # Sensitive only to raw[10] (global queue): margin = 5 - x[10].
        queue_model = _zero_model()
        queue_model["w1"][0][10] = 1
        queue_model["w2"][2][0] = 1
        queue_model["b2"][3] = 5
        self.assertEqual(
            summarize(queue_model, [0] * 9, 600),
            {
                "cells": 256,
                "switch_cells": 5 * 16,
                "ties": 16,
                "min_margin": -10,
                "max_margin": 5,
                "decision": "depends",
            },
        )

        # Joint non-linear model driven by both unknown features plus known features.
        rng = random.Random(202644)
        joint_model = {
            "w1": [[rng.randint(-8, 8) for _ in range(12)] for _ in range(16)],
            "b1": [rng.randint(-20, 20) for _ in range(16)],
            "w2": [[rng.randint(-5, 5) for _ in range(16)] for _ in range(4)],
            "b2": [rng.randint(-100, 100) for _ in range(4)],
        }
        roster_stock = [4, 1, 2, 3, 0, 1, 250, 45, 75]
        seconds = 840
        snap_model = deepcopy(joint_model)
        snap_stock = list(roster_stock)

        got = summarize(joint_model, roster_stock, seconds)
        expected = _reference_summary(joint_model, roster_stock, seconds)
        self.assertEqual(got, expected)
        self.assertEqual(joint_model, snap_model)
        self.assertEqual(roster_stock, snap_stock)
        self.assertEqual(
            set(got.keys()),
            {"cells", "switch_cells", "ties", "min_margin", "max_margin", "decision"},
        )
        for key in ("cells", "switch_cells", "ties", "min_margin", "max_margin"):
            self.assertIs(type(got[key]), int)
        self.assertIs(type(got["decision"]), str)

        # Negative housing headroom and values > 15 fold into 0 and 15 via net_fork.encode.
        for raw_headroom in (-100, -1, 0, 15, 16, 200):
            for raw_queue in (0, 15, 16, 200):
                clipped_x = net_fork.encode(
                    [*roster_stock, min(15, max(0, raw_headroom)), min(15, raw_queue), seconds]
                )
                raw_x = net_fork.encode([*roster_stock, raw_headroom, raw_queue, seconds])
                self.assertEqual(raw_x, clipped_x)
                scores = net_decode.score(joint_model, raw_x)
                margin = scores[3] - scores[2]
                self.assertGreaterEqual(margin, got["min_margin"])
                self.assertLessEqual(margin, got["max_margin"])

    def test_fixed_decisions_and_single_cell_flips(self) -> None:
        # Always keep (strictly negative everywhere).
        always_keep = _zero_model()
        always_keep["w1"][0][9] = 1
        always_keep["w1"][0][10] = 1
        always_keep["w2"][3][0] = 1
        always_keep["b2"][2] = 50
        self.assertEqual(
            summarize(always_keep, [0] * 9, 600),
            {
                "cells": 256,
                "switch_cells": 0,
                "ties": 0,
                "min_margin": -50,
                "max_margin": -20,
                "decision": "keep",
            },
        )

        # Always switch (strictly positive everywhere, with non-constant margin).
        always_switch = _zero_model()
        always_switch["w1"][0][9] = 2
        always_switch["w1"][0][10] = 1
        always_switch["w2"][3][0] = 1
        always_switch["b2"][3] = 1
        self.assertEqual(
            summarize(always_switch, [0] * 9, 600),
            {
                "cells": 256,
                "switch_cells": 256,
                "ties": 0,
                "min_margin": 1,
                "max_margin": 46,
                "decision": "switch",
            },
        )

        # Single switching cell at (15, 15): margin = relu(x[9] + x[10] - 29).
        one_switch = _zero_model()
        one_switch["w1"][0][9] = 1
        one_switch["w1"][0][10] = 1
        one_switch["b1"][0] = -29
        one_switch["w2"][3][0] = 1
        self.assertEqual(
            summarize(one_switch, [0] * 9, 600),
            {
                "cells": 256,
                "switch_cells": 1,
                "ties": 255,
                "min_margin": 0,
                "max_margin": 1,
                "decision": "depends",
            },
        )

        # Single non-switching cell at (0, 0): margin = x[9] + x[10].
        one_keep = _zero_model()
        one_keep["w1"][0][9] = 1
        one_keep["w1"][0][10] = 1
        one_keep["w2"][3][0] = 1
        self.assertEqual(
            summarize(one_keep, [0] * 9, 600),
            {
                "cells": 256,
                "switch_cells": 255,
                "ties": 1,
                "min_margin": 0,
                "max_margin": 30,
                "decision": "depends",
            },
        )

    def test_ties_semantics(self) -> None:
        # All 256 cells tied at 0 (even with non-zero equal scores[2] and scores[3]) -> keep.
        all_ties = _zero_model()
        all_ties["b2"][2] = 42
        all_ties["b2"][3] = 42
        self.assertEqual(
            summarize(all_ties, [0] * 9, 0),
            {
                "cells": 256,
                "switch_cells": 0,
                "ties": 256,
                "min_margin": 0,
                "max_margin": 0,
                "decision": "keep",
            },
        )

        # Mix of ties and strictly negative margins -> keep (all <= 0).
        neg_and_ties = _zero_model()
        neg_and_ties["w1"][0][9] = 1
        neg_and_ties["w1"][0][10] = 1
        neg_and_ties["w2"][2][0] = 1
        self.assertEqual(
            summarize(neg_and_ties, [0] * 9, 0),
            {
                "cells": 256,
                "switch_cells": 0,
                "ties": 1,
                "min_margin": -30,
                "max_margin": 0,
                "decision": "keep",
            },
        )

    def test_valid_range_boundaries_and_no_pre_truncation(self) -> None:
        # Linear probe reading each known feature x[0..8] and x[11] directly.
        probe = _zero_model()
        for j in (*range(9), 11):
            probe["w1"][j][j] = 1
            probe["w2"][3][j] = 1

        # Unit counts > 15 must be accepted and clipped only by net_fork.encode;
        # stock (food/50, wood/5, gold/25) must NOT be pre-truncated before division.
        self.assertEqual(
            summarize(probe, [25, 16, 100, 999, 15, 17, 749, 74, 374], 1499),
            {
                "cells": 256,
                "switch_cells": 256,
                "ties": 0,
                "min_margin": 6 * 15 + 14 + 14 + 14 + 14,
                "max_margin": 6 * 15 + 14 + 14 + 14 + 14,
                "decision": "switch",
            },
        )
        self.assertEqual(
            summarize(probe, [0, 0, 0, 0, 0, 0, 750, 75, 375], 1500),
            {
                "cells": 256,
                "switch_cells": 256,
                "ties": 0,
                "min_margin": 60,
                "max_margin": 60,
                "decision": "switch",
            },
        )
        # Step boundaries for stock divisors and seconds offset (600s, step 60s).
        self.assertEqual(summarize(probe, [0, 0, 0, 0, 0, 0, 49, 4, 24], 659)["max_margin"], 0)
        self.assertEqual(summarize(probe, [0, 0, 0, 0, 0, 0, 50, 5, 25], 660)["min_margin"], 4)
        self.assertEqual(summarize(probe, [0] * 9, 0)["max_margin"], 0)
        self.assertEqual(summarize(probe, [0] * 9, 600)["max_margin"], 0)
        self.assertEqual(summarize(probe, [0] * 9, 10**6)["min_margin"], 15)

        # Extreme quantized weights (+/-127) and biases (+/-32767).
        extreme = {
            "w1": [[127] * 12 for _ in range(16)],
            "b1": [32767] * 16,
            "w2": [[0] * 16, [0] * 16, [-127] * 16, [127] * 16],
            "b2": [0, 0, -32767, 32767],
        }
        got = summarize(extreme, [15] * 6 + [750, 75, 375], 1500)
        h_min = 32767 + 10 * 15 * 127
        h_max = 32767 + 12 * 15 * 127
        self.assertEqual(
            got,
            {
                "cells": 256,
                "switch_cells": 256,
                "ties": 0,
                "min_margin": 2 * (32767 + 16 * h_min * 127),
                "max_margin": 2 * (32767 + 16 * h_max * 127),
                "decision": "switch",
            },
        )

    def test_rejects_malformed_and_malicious_inputs(self) -> None:
        valid_model = _zero_model()
        valid_stock = [0] * 9

        # Invalid models: wrong dimensions (including H=8 and H=32), ragged rows,
        # bad keys, wrong types, out-of-range quantized parameters.
        ragged_w1 = deepcopy(valid_model)
        ragged_w1["w1"][15] = [0] * 11
        ragged_w2 = deepcopy(valid_model)
        ragged_w2["w2"][3] = [0] * 15
        bad_models: list[object] = [
            None,
            123,
            "model",
            [],
            {},
            {"w1": valid_model["w1"]},
            {**valid_model, "extra": 0},
            *(_zero_model(16, d, 4) for d in (1, 11, 13, 32)),
            *(_zero_model(h, 12, 4) for h in (0, 1, 8, 15, 17, 32, 33)),
            *(_zero_model(16, 12, out) for out in (0, 3, 5)),
            {**valid_model, "b1": [0] * 15},
            {**valid_model, "b1": [0] * 17},
            {**valid_model, "b2": [0] * 3},
            {**valid_model, "b2": [0] * 5},
            ragged_w1,
            ragged_w2,
            {**valid_model, "w1": tuple(valid_model["w1"])},
            {**valid_model, "w1": [tuple([0] * 12)] + [[0] * 12 for _ in range(15)]},
            {**valid_model, "b1": tuple([0] * 16)},
            {**valid_model, "w2": tuple(valid_model["w2"])},
            {**valid_model, "b2": tuple([0] * 4)},
            {**valid_model, "w1": [[128] + [0] * 11] + [[0] * 12 for _ in range(15)]},
            {**valid_model, "w1": [[-128] + [0] * 11] + [[0] * 12 for _ in range(15)]},
            {**valid_model, "w2": [[128] + [0] * 15] + [[0] * 16 for _ in range(3)]},
            {**valid_model, "w2": [[-128] + [0] * 15] + [[0] * 16 for _ in range(3)]},
            {**valid_model, "b1": [32768] + [0] * 15},
            {**valid_model, "b1": [-32768] + [0] * 15},
            {**valid_model, "b2": [0, 0, 0, 32768]},
            {**valid_model, "b2": [0, 0, -32768, 0]},
            {**valid_model, "w1": [[True] + [0] * 11] + [[0] * 12 for _ in range(15)]},
            {**valid_model, "b1": [False] + [0] * 15},
            {**valid_model, "w2": [[0.0] + [0] * 15] + [[0] * 16 for _ in range(3)]},
            {**valid_model, "b2": [0, 0, 0, "0"]},
            {**valid_model, "b2": [0, 0, None, 0]},
        ]
        for idx, bad_model in enumerate(bad_models):
            with self.subTest(bad_model_case=idx), self.assertRaises(ValueError):
                summarize(bad_model, valid_stock, 600)

        # Invalid roster_stock: non-list, list subclass, wrong length, negative, bool, non-int.
        bad_stocks: list[object] = [
            None,
            0,
            "012345678",
            b"012345678",
            (0,) * 9,
            range(9),
            {i: 0 for i in range(9)},
            _ListSub([0] * 9),
            [],
            [0] * 8,
            [0] * 10,
            [0] * 12,
            [-1] + [0] * 8,
            [0] * 8 + [-1],
            [True] + [0] * 8,
            [0] * 8 + [False],
            [0.0] + [0] * 8,
            ["0"] + [0] * 8,
            [None] + [0] * 8,
            [_IntTag.ZERO] + [0] * 8,
        ]
        for bad_stock in bad_stocks:
            with self.subTest(bad_stock=bad_stock), self.assertRaises(ValueError):
                summarize(valid_model, bad_stock, 600)  # type: ignore[arg-type]

        # Invalid seconds: negative, bool, non-int, IntEnum.
        bad_seconds: list[object] = [
            -1,
            -600,
            True,
            False,
            0.0,
            600.0,
            "600",
            None,
            [600],
            _IntTag.ZERO,
        ]
        for bad_sec in bad_seconds:
            with self.subTest(bad_seconds=bad_sec), self.assertRaises(ValueError):
                summarize(valid_model, valid_stock, bad_sec)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

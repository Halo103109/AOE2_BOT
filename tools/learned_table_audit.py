"""Audit equivalence between a compact apprentice decision table and compiled PER rules.

Compiles a verified ``training.apprentice.compact`` integer table via
``tools.learned_tree.compile_table`` and executes each ``(x, legal)`` sample on
``tools.learned_vm.run`` with an explicit goal layout, verifying exact agreement
with ``training.apprentice.compact.predict`` (and fallback ``output=0`` whenever
no candidate at the reached leaf is legal).
"""
from __future__ import annotations

from collections.abc import Iterable

from tools.native_per_scan import inspect_per
from training.apprentice import compact

__all__ = ["audit"]

GATE_GOAL = 12498
OUTPUT_GOAL = 12499
FIRST_GOAL = 12500


def _leaf_candidates(table: dict, x: dict[str, int]) -> list[str]:
    """Walk ``table['nodes']`` from root to the leaf reached by ``x``."""
    features = table["features"]
    actions = table["actions"]
    nodes = table["nodes"]
    idx = 0
    while nodes[idx][0] == compact.BRANCH:
        _, fid, threshold, left, right = nodes[idx]
        idx = left if x[features[fid]] <= threshold else right
    return [actions[aid] for aid in nodes[idx][1:]]


def audit(table: dict, samples: Iterable[tuple[dict[str, int], list[str]]]) -> dict:
    """Compare compact table predictions against compiled PER execution on ``samples``."""
    compact.check(table)
    if isinstance(samples, (str, bytes, bytearray, dict)):
        raise TypeError("samples must be an iterable of (x, legal) pairs")

    table_features = table["features"]
    table_actions = table["actions"]
    feature_goals = {
        name: FIRST_GOAL + idx for idx, name in enumerate(table_features)
    }
    legal_start = FIRST_GOAL + len(table_features)
    legal_goals = {
        action: legal_start + idx for idx, action in enumerate(table_actions)
    }
    codes = {action: idx for idx, action in enumerate(table_actions, start=1)}
    code_to_action = {code: action for action, code in codes.items()}

    from tools import learned_tree, learned_vm

    program = learned_tree.compile_table(
        table,
        features=dict(feature_goals),
        legal=dict(legal_goals),
        codes=dict(codes),
        gate=GATE_GOAL,
        output=OUTPUT_GOAL,
    )
    if not isinstance(program, str):
        raise TypeError("compiled PER program must be a str")
    normalized = program.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.isascii():
        raise ValueError("compiled PER program must be ASCII")
    scan = inspect_per(normalized.encode("ascii"))

    rows = 0
    matched = 0
    fallback = 0

    for sample in samples:
        if not isinstance(sample, (tuple, list)) or len(sample) != 2:
            raise ValueError(f"sample {rows} must be a (x, legal) pair")
        x, legal = sample
        expected = compact.predict(table, x, legal)

        allowed = frozenset(legal)
        leaf_choice = next(
            (action for action in _leaf_candidates(table, x) if action in allowed),
            None,
        )

        goals: dict[int, int] = {
            GATE_GOAL: 1,
            OUTPUT_GOAL: 0,
        }
        for name, gid in feature_goals.items():
            goals[gid] = x[name]
        for action, gid in legal_goals.items():
            goals[gid] = 1 if action in allowed else 0

        out_goals = learned_vm.run(normalized, goals, {})
        if not isinstance(out_goals, dict) or OUTPUT_GOAL not in out_goals:
            raise ValueError(
                f"sample {rows}: VM result missing output goal {OUTPUT_GOAL}"
            )
        actual_code = out_goals[OUTPUT_GOAL]
        if type(actual_code) is not int:
            raise ValueError(
                f"sample {rows}: VM output goal must be a plain int, got {actual_code!r}"
            )

        if leaf_choice is None:
            if expected != legal[0]:
                raise ValueError(
                    f"sample {rows}: compact.predict {expected!r} disagrees with fallback {legal[0]!r}"
                )
            if actual_code != 0:
                actual_label = code_to_action.get(actual_code, "<unknown>")
                raise ValueError(
                    f"sample {rows}: expected fallback output 0 when no leaf candidate is legal, "
                    f"got {actual_label!r} (code {actual_code})"
                )
            fallback += 1
        else:
            if expected != leaf_choice:
                raise ValueError(
                    f"sample {rows}: compact.predict {expected!r} disagrees with leaf choice {leaf_choice!r}"
                )
            expected_code = codes[expected]
            if actual_code != expected_code:
                actual_label = (
                    "<fallback>"
                    if actual_code == 0
                    else code_to_action.get(actual_code, "<unknown>")
                )
                raise ValueError(
                    f"sample {rows}: prediction mismatch: expected {expected!r} "
                    f"(code {expected_code}), got {actual_label!r} (code {actual_code})"
                )
            matched += 1

        rows += 1

    return {
        "rows": rows,
        "matched": matched,
        "fallback": fallback,
        "rules": scan["rules"],
        "sha256": scan["sha256"],
    }

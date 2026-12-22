"""Descriptive stability summary across three random initializations per order.

Pure descriptive statistics for one training method on simulated orders: no
model selection, sample filtering, parameter fitting, or majority-vote ordering.
"""

from __future__ import annotations

from fractions import Fraction


def summarize(votes: list[list[bool]], groups: list[str]) -> dict[str, int | float]:
    """Summarize vote agreement across three initializations with equal group weight."""
    if type(votes) is not list or type(groups) is not list or not votes or len(votes) != len(groups):
        raise ValueError("votes and groups must be non-empty lists of equal length")
    unanimous_bow = unanimous_skirm = split_orders = 0
    by_group: dict[str, list[Fraction]] = {}
    for idx, (row, group) in enumerate(zip(votes, groups)):
        if type(row) is not list or len(row) != 3 or any(type(v) is not bool for v in row):
            raise ValueError(f"votes[{idx}] must be a list of exactly 3 bools")
        if type(group) is not str or not group.strip():
            raise ValueError(f"groups[{idx}] must be a non-empty string")
        a, b, c = row
        diff = (a != b) + (a != c) + (b != c)
        if diff:
            split_orders += 1
        elif a:
            unanimous_skirm += 1
        else:
            unanimous_bow += 1
        by_group.setdefault(group, []).append(Fraction(diff, 3))
    group_means = [sum(rates) / len(rates) for rates in by_group.values()]
    return {
        "orders": len(votes),
        "groups": len(by_group),
        "unanimous_bow": unanimous_bow,
        "unanimous_skirm": unanimous_skirm,
        "split_orders": split_orders,
        "split_groups": sum(any(rates) for rates in by_group.values()),
        "mean_disagreement": float(sum(group_means) / len(group_means)),
    }

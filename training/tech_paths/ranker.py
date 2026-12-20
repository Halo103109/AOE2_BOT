"""Deterministic pairwise logistic ranking on observable dependency graph features."""

from __future__ import annotations

from collections import defaultdict, deque
from math import exp, isfinite, log1p

from .solver import ZERO, total, work

FEATURES = (
    "target", "building", "research", "age_step", "reciprocal_distance", "parents",
    "single_choice_chain", "producer", "required", "threshold", "bypass", "age",
    "nominal_resources", "serial_time", "max_budget_fraction", "target_shortfall",
)
PARAMS = {"epochs": 32, "step": 1.25, "l2": 0.002}


def proposals(board, goal, done, stock):
    """Pending ancestors only. No proof membership, oracle costs or entity IDs as features."""
    if goal in board.disabled:
        return {}
    queue = deque([(goal, 0, True)])
    distances = {}
    roles = defaultdict(set)
    parents = defaultdict(set)
    required = set()
    expanded = set()
    while queue:
        key, depth, hard = queue.popleft()
        if (key, hard) in expanded or key in done or key in board.disabled:
            continue
        expanded.add((key, hard))
        if hard:
            required.add(key)
        distances.setdefault(key, depth)
        for gate in board.gates(key):
            need = gate.pending(done)
            if not need:
                continue
            options = set(gate.choices + gate.bypass).difference(done, board.disabled)
            for child in sorted(options):
                parents[child].add(key)
                roles[child].add("bypass" if child in gate.bypass else gate.role)
                queue.append((child, depth + 1, hard and len(options) == 1))
    rows = {}
    for key in sorted(distances):
        if not board.ready(key, done, stock):
            continue
        price = board.prices[key]
        demand = board.prices[goal]
        rows[key] = tuple(map(float, (
            key == goal, key in board.types and key != goal, key in board.techs,
            key in board.techs and bool(board.techs[key].new_age),
            1 / (distances[key] + 1), len(parents[key]) / 3, key in required,
            *(role in roles[key] for role in ("producer", "required", "threshold", "bypass", "age")),
            sum(price[:4]) / 500, price[-1] / 100_000,
            max(fee / max(1, have) for fee, have in zip(price[:4], stock, strict=True)),
            key != goal and any(fee + need > have for fee, need, have in
                                zip(price[:4], demand[:4], stock, strict=True)),
        )))
        if len(rows[key]) != len(FEATURES):
            raise AssertionError("invalid feature schema")
    return rows


def examples(queries):
    """Every informative query has unit mass, shared over strictly ordered pairs."""
    masses = defaultdict(float)
    informative = 0
    pairs = 0
    for query in queries:
        oracle = query["teacher"]
        if oracle["status"] != "ok":
            continue
        positive = [a for a, v in oracle["values"].items() if v == oracle["cost"]]
        negative = [a for a, v in oracle["values"].items() if v != oracle["cost"]]
        if not positive or not negative:
            continue
        n = len(positive) * len(negative)
        informative += 1
        pairs += n
        for p in positive:
            for q in negative:
                delta = tuple(x - y for x, y in zip(query["features"][p], query["features"][q], strict=True))
                masses[delta] += 1 / n
    if not informative:
        raise ValueError("no ordered training pairs")
    return [(d, fraction / informative) for d, fraction in sorted(masses.items())], informative, pairs


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def optimize(batch, stop, checkpoint=None, params=PARAMS):
    """Full-batch gradient descent, no hidden optimizer or RNG state."""
    start = checkpoint["epoch"] if checkpoint is not None else 0
    weights = list(checkpoint["weights"]) if checkpoint is not None else [0.] * len(FEATURES)
    if (not 0 <= start < stop <= params["epochs"] or len(weights) != len(FEATURES)
            or not all(map(isfinite, weights))):
        raise ValueError("invalid training position or weights")
    log = []
    for epoch in range(start, stop):
        grad = [params["l2"] * w for w in weights]
        loss = params["l2"] * dot(weights, weights) / 2
        for d, fraction in batch:
            z = dot(weights, d)
            loss += fraction * (max(-z, 0) + log1p(exp(-abs(z))))
            slope = fraction * (exp(-z) / (1 + exp(-z)) if z >= 0 else 1 / (1 + exp(z)))
            for j, x in enumerate(d):
                grad[j] -= slope * x
        weights = [w - params["step"] * g for w, g in zip(weights, grad, strict=True)]
        if not isfinite(loss) or not all(map(isfinite, weights)):
            raise ArithmeticError("non-finite training step")
        log.append({"epoch": epoch + 1, "loss_before_step": loss})
    return {"epoch": stop, "weights": weights}, log


def choose(method, board, candidates, weights):
    if method == "cheap":
        return min(candidates, key=lambda k: (work(board.prices[k]), k))
    if method == "near":
        index = FEATURES.index("reciprocal_distance")
        return min(candidates, key=lambda k: (-candidates[k][index], work(board.prices[k]), k))
    if method != "learned":
        raise ValueError(method)
    return min(candidates, key=lambda k: (-dot(weights, candidates[k]), work(board.prices[k]), k))


def rollout(method, board, goal, bank, weights):
    """No look-ahead or rescue by the oracle. Check each full or partial path independently."""
    done = board.initial
    stock = bank
    actions = []
    spent = ZERO
    while goal not in done:
        candidates = proposals(board, goal, done, stock)
        if not candidates:
            break
        key = choose(method, board, candidates, weights)
        actions.append(key)
        done = done | {key}
        spent = total(spent, board.prices[key])
        stock = tuple(a - b for a, b in zip(bank, spent[:4], strict=True))
    if spent != board.replay(actions, bank, goal):
        raise AssertionError("static trajectory charge mismatch")
    return {"path": actions, "spent": spent, "complete": goal in done}

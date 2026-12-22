"""Offline pure-stdlib verification of paired economy imitation artifacts."""
from __future__ import annotations

from collections.abc import Mapping
import math

from training.economy import batch, policy

SCHEMA, STEPS, LOSS_TOL, ACC_TOL = "ab.eco.paired-clone.v1", 320, 1e-4, 0.005
SEEDS = tuple(17 + 101 * i for i in range(32))
MODEL_SHAPES = (("w1", 16, 13), ("b1", 16, None), ("w2", 5, 16), ("b2", 5, None))


def _finite(value: object, label: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be finite")
    try:
        num = float(value)
    except OverflowError:
        raise ValueError(f"{label} must be finite") from None
    if not math.isfinite(num):
        raise ValueError(f"{label} must be finite")
    return num


def _vec(value: object, n: int, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ValueError(f"{label} must have length {n}")
    return [_finite(v, label) for v in value]


def _check_model(model: object, idx: int) -> None:
    if not isinstance(model, Mapping) or set(model) != {"w1", "b1", "w2", "b2"}:
        raise ValueError(f"models[{idx}] must have keys w1, b1, w2, b2")
    for key, rows, cols in MODEL_SHAPES:
        val, label = model[key], f"models[{idx}].{key}"
        if cols is None:
            _vec(val, rows, label)
        elif not isinstance(val, (list, tuple)) or len(val) != rows:
            raise ValueError(f"{label} must have shape ({rows}, {cols})")
        else:
            for r, row in enumerate(val):
                _vec(row, cols, f"{label}[{r}]")


def _evaluate(model: Mapping[str, object], rows: list[tuple[list[float], list[float], list[float]]], col: int) -> dict[str, float]:
    losses, hits = [], 0
    for row in rows:
        probs = policy.forward(model, row[0])
        if len(probs) != 5 or not all(math.isfinite(p) for p in probs):
            raise ValueError("non-finite policy probabilities")
        target, loss = row[col], 0.0
        for p, y in zip(probs, target, strict=True):
            if y > 0.0:
                if p <= 0.0:
                    raise ValueError("zero probability for positive target")
                loss -= y * math.log(p)
        losses.append(loss)
        hits += int(max(range(5), key=probs.__getitem__) == max(range(5), key=target.__getitem__))
    return {"loss": math.fsum(losses) / len(rows), "accuracy": hits / len(rows)}


def verify(data: Mapping[str, object], result: Mapping[str, object]) -> dict[str, object]:
    """Verify paired imitation result against dataset without importing torch."""
    if not isinstance(data, Mapping) or not isinstance(result, Mapping) or data.get("schema") != SCHEMA:
        raise ValueError(f"expected mappings with schema {SCHEMA!r}")
    raw_valid = data.get("valid")
    if not isinstance(raw_valid, (list, tuple)) or not raw_valid:
        raise ValueError("data.valid must be a non-empty sequence")
    rows = []
    for i, row in enumerate(raw_valid):
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError(f"valid[{i}] must be (x, mixed, control)")
        x, mixed, control = _vec(row[0], 13, f"valid[{i}][0]"), _vec(row[1], 5, f"valid[{i}][1]"), _vec(row[2], 5, f"valid[{i}][2]")
        if any(min(d) < 0.0 or abs(math.fsum(d) - 1.0) > 1e-4 for d in (mixed, control)):
            raise ValueError(f"valid[{i}] targets must be valid distributions")
        rows.append((x, mixed, control))
    try:
        if result.get("job") != batch.digest(data):
            raise ValueError("result.job does not match data digest")
    except TypeError as exc:
        raise ValueError("data is not JSON-serializable") from exc
    if type(result.get("step")) is not int or result["step"] != STEPS:
        raise ValueError(f"result.step must be {STEPS}")
    seeds = result.get("seeds")
    if not isinstance(seeds, (list, tuple)) or len(seeds) != len(SEEDS) or any(type(s) is not int for s in seeds) or tuple(seeds) != SEEDS:
        raise ValueError("result.seeds mismatch")
    models, count = result.get("models"), 2 * len(SEEDS)
    if not isinstance(models, (list, tuple)) or len(models) != count:
        raise ValueError(f"result.models must have length {count}")
    for i, model in enumerate(models):
        _check_model(model, i)
    history = result.get("history")
    if not isinstance(history, (list, tuple)) or not history or not isinstance(history[-1], Mapping):
        raise ValueError("result.history must be non-empty")
    last = history[-1]
    if type(last.get("step")) is not int or last["step"] != STEPS:
        raise ValueError(f"result.history[-1].step must be {STEPS}")
    rep_valid = _vec(last.get("valid"), count, "history[-1].valid")
    rep_agree = _vec(last.get("agreement"), count, "history[-1].agreement")
    best = result.get("best")
    if any(not 0.0 <= a <= 1.0 for a in rep_agree) or type(best) is not int or not 0 <= best < len(SEEDS) or rep_valid[best] != min(rep_valid[: len(SEEDS)]):
        raise ValueError("invalid agreement or result.best")
    n, acc_tol, out = len(rows), max(ACC_TOL, 1.0 / len(rows)), {}
    for label, idx, col in (("C", best, 1), ("C0", best + len(SEEDS), 2)):
        metrics = _evaluate(models[idx], rows, col)
        if abs(metrics["loss"] - rep_valid[idx]) > LOSS_TOL or abs(metrics["accuracy"] - rep_agree[idx]) > acc_tol:
            raise ValueError(f"{label} validation metrics mismatch")
        out[label] = metrics
    return {"index": best, "seed": seeds[best], "C": out["C"], "C0": out["C0"], "n": n}

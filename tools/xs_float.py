"""Compare float64 apprentice MLP inference against sequential float32 arithmetic.

Models single-precision XS-style evaluation over an entire sample panel:
``(x - mean) / scale`` in float32, followed by two affine layers accumulated
from bias in original index order using separate float32 multiply then add
(without BLAS or FMA), ReLU, legal masking, and model-order tie-breaking.
Labels are never accepted or used.
"""
from __future__ import annotations

from collections.abc import Iterable
from hashlib import sha256
import math

from tools import xs_inputs, xs_readback
from training.apprentice import batch_data, compiled, student

__all__ = ["compare"]

NEAR_TIE_MARGIN = 1e-4
ABSTAIN_CODE = 255


def _check_x(x: object, idx: int) -> dict[str, int]:
    if type(x) is not dict:
        raise TypeError(f"sample {idx}: x must be a dict, got {type(x).__name__}")
    for key, value in x.items():
        if type(key) is not str:
            raise TypeError(f"sample {idx}: x key {key!r} must be a str")
        if not key:
            raise ValueError(f"sample {idx}: x keys must be non-empty strings")
        if key in student.RESERVED:
            raise ValueError(f"sample {idx}: x must not contain reserved key {key!r}")
        if type(value) is not int:
            raise TypeError(
                f"sample {idx}: x[{key!r}] must be a plain int, got {type(value).__name__}"
            )
    return x


def _check_legal(legal: object, idx: int) -> list[str]:
    if type(legal) is not list:
        raise TypeError(f"sample {idx}: legal must be a list, got {type(legal).__name__}")
    if not 1 <= len(legal) <= student.MAX_A:
        raise ValueError(
            f"sample {idx}: legal needs 1..{student.MAX_A} entries, got {len(legal)}"
        )
    seen: set[str] = set()
    for pos, name in enumerate(legal):
        if type(name) is not str or not name:
            raise ValueError(f"sample {idx}: legal[{pos}] must be a non-empty string")
        if name in seen:
            raise ValueError(f"sample {idx}: legal repeats {name!r}")
        seen.add(name)
    return legal


def _to_f32(np, values, expected_shape: tuple[int, ...], name: str):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        arr = np.asarray(values, dtype=np.float32)
    if arr.shape != expected_shape or arr.dtype != np.float32:
        raise ValueError(
            f"{name} shape/dtype mismatch: got {arr.shape} {arr.dtype}, "
            f"expected {expected_shape} float32"
        )
    if not np.all(np.isfinite(arr)):
        raise OverflowError(f"non-finite float32 values in {name}")
    return arr


def _affine_f32(np, inp, weights, bias, name: str):
    n_rows, in_dim = inp.shape
    out_dim, w_in = weights.shape
    if w_in != in_dim or bias.shape != (out_dim,):
        raise ValueError(f"shape mismatch in {name}")
    acc = np.broadcast_to(bias, (n_rows, out_dim)).astype(np.float32, copy=True)
    prod = np.empty((n_rows, out_dim), dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for j in range(in_dim):
            np.multiply(inp[:, j:j + 1], weights[:, j], out=prod)
            np.add(acc, prod, out=acc)
    if not np.all(np.isfinite(acc)):
        raise OverflowError(f"non-finite float32 values in {name}")
    return acc


def _forward_f32(np, x_mat, mean32, scale32, w1_32, b1_32, w2_32, b2_32):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        z = np.subtract(x_mat, mean32, dtype=np.float32)
        np.divide(z, scale32, out=z, dtype=np.float32)
    if not np.all(np.isfinite(z)):
        raise OverflowError("non-finite float32 values in z")
    h = _affine_f32(np, z, w1_32, b1_32, "hidden")
    np.maximum(np.float32(0.0), h, out=h)
    return _affine_f32(np, h, w2_32, b2_32, "logits")


def _decode(np, model, source):
    """Use the numbers recovered from the source, checking every scalar including zeros."""
    decoded = xs_readback.decode(source)
    for key in ("mean", "scale", "w1", "b1", "w2", "b2"):
        original = np.asarray(model[key], dtype=np.float32)
        if not np.array_equal(np.asarray(decoded[key], dtype=np.float64), original):
            raise ValueError(f"exported {key} differs from frozen float32 values")
    return decoded


def compare(model: dict, samples: Iterable[tuple[dict[str, int], list[str]]],
            *, source: str | None = None, bridge=None) -> dict:
    """Compare compiled float64 decisions/logits against sequential float32.

    If supplied, read the actual XS arithmetic and check every model constant,
    feature Goal and legal bit before feeding the encoded data to the float32 path.
    This does not model the engine's XS runtime.
    """
    import numpy as np

    frozen = compiled.compile_model(model)
    params = model if source is None else _decode(np, model, source)
    if bridge is not None and source is None:
        raise ValueError("the observation bridge requires an XS network")
    encoder = None if source is None else xs_inputs.Encoder(model)
    features = tuple(model["features"])
    actions = tuple(model["actions"])
    n_features = len(features)
    n_actions = len(actions)
    n_hidden = len(model["w1"])
    if n_actions >= ABSTAIN_CODE:
        raise ValueError(f"too many actions for 1-byte index encoding: {n_actions}")

    mean32 = _to_f32(np, params["mean"], (n_features,), "mean")
    scale32 = _to_f32(np, params["scale"], (n_features,), "scale")
    if not np.all(scale32 > np.float32(0.0)):
        raise ValueError("scale must remain strictly positive in float32")
    w1_32 = _to_f32(np, params["w1"], (n_hidden, n_features), "w1")
    b1_32 = _to_f32(np, params["b1"], (n_hidden,), "b1")
    w2_32 = _to_f32(np, params["w2"], (n_actions, n_hidden), "w2")
    b2_32 = _to_f32(np, params["b2"], (n_actions,), "b2")

    if isinstance(samples, (str, bytes, bytearray, dict)):
        raise TypeError("samples must be an iterable of (x, legal) pairs")

    spec = {"features": list(features), "actions": list(actions)}
    x_rows: list[list[int]] = []
    ref_rows: list[list[float]] = []
    legal_masks: list[list[bool]] = []
    ref_codes = bytearray()
    observations = []
    near_ties = 0
    min_margin: float | None = None

    for idx, sample in enumerate(samples):
        if not isinstance(sample, (tuple, list)) or len(sample) != 2:
            raise ValueError(f"sample {idx} must be a (x, legal) pair")
        raw_x, legal = sample
        _check_x(raw_x, idx)
        _check_legal(legal, idx)
        if bridge is not None:
            observations.append((raw_x, legal))

        try:
            feat = batch_data.transformed(spec, raw_x, legal)
        except KeyError as exc:
            raise ValueError(f"sample {idx}: missing feature {exc.args[0]!r}") from None

        ref_table = frozen.scores(feat)
        ref_scores = [ref_table[name] for name in actions]
        x_row = [feat[name] for name in features]
        ref_rows.append(ref_scores)

        allowed = frozenset(legal)
        mask_row = [name in allowed for name in actions]
        if encoder is not None:
            goals = encoder.encode(raw_x, legal)
            values = [goals[xs_readback.FEATURE + i] for i in range(n_features)]
            bits = [goals[xs_readback.LEGAL + i] for i in range(n_actions)]
            if (values != x_row or bits != mask_row or len(goals) != n_features + n_actions
                    or any(type(v) is not int for v in goals.values())):
                raise ValueError(f"sample {idx}: XS feature or menu Goal mismatch")
            x_row, mask_row = values, [v == 1 for v in bits]
        x_rows.append(x_row)
        legal_masks.append(mask_row)
        known_indices = [i for i, ok in enumerate(mask_row) if ok]

        if not known_indices:
            ref_codes.append(ABSTAIN_CODE)
            continue

        best_idx = known_indices[0]
        best_score = ref_scores[best_idx]
        for cand_idx in known_indices[1:]:
            score = ref_scores[cand_idx]
            if score > best_score:
                best_idx = cand_idx
                best_score = score
        ref_codes.append(best_idx)

        if len(known_indices) >= 2:
            top1 = -math.inf
            top2 = -math.inf
            for cand_idx in known_indices:
                score = ref_scores[cand_idx]
                if score > top1:
                    top2 = top1
                    top1 = score
                elif score > top2:
                    top2 = score
            margin = top1 - top2
            if not math.isfinite(margin):
                raise OverflowError(f"sample {idx}: reference margin overflow")
            if margin <= NEAR_TIE_MARGIN:
                near_ties += 1
            if min_margin is None or margin < min_margin:
                min_margin = margin

    rows = len(x_rows)
    if rows == 0:
        empty_hash = sha256(b"").hexdigest()
        return {
            "rows": 0,
            "matched": 0,
            "changed": 0,
            "abstained": 0,
            "max_abs_error": 0.0,
            "near_ties": 0,
            "min_margin": None,
            "reference_sha256": empty_hash,
            "float32_sha256": empty_hash,
        }

    x_mat = _to_f32(np, x_rows, (rows, n_features), "x")
    logits32 = _forward_f32(np, x_mat, mean32, scale32, w1_32, b1_32, w2_32, b2_32)

    ref_mat = np.asarray(ref_rows, dtype=np.float64)
    if ref_mat.shape != (rows, n_actions) or not np.all(np.isfinite(ref_mat)):
        raise ValueError("invalid reference logits shape or values")

    with np.errstate(over="ignore", invalid="ignore"):
        max_abs_error = float(np.max(np.abs(ref_mat - logits32.astype(np.float64))))
    if not math.isfinite(max_abs_error):
        raise OverflowError("non-finite max_abs_error")

    mask_arr = np.asarray(legal_masks, dtype=bool)
    has_legal = mask_arr.any(axis=1)
    masked32 = np.where(mask_arr, logits32, np.float32(-np.inf))
    f32_best = np.argmax(masked32, axis=1)
    f32_codes = np.where(has_legal, f32_best, ABSTAIN_CODE).astype(np.uint8)
    if bridge is not None:
        # Replay the front end with the batch result only if the XS function
        # presents the exact Goal values and legal menu used for this row.
        for (x, legal), values, mask, code in zip(
                observations, x_rows, legal_masks, f32_codes.tolist(), strict=True):
            bridge.check(x, legal, values, mask, -1 if code == ABSTAIN_CODE else code)
    ref_arr = np.frombuffer(ref_codes, dtype=np.uint8)

    abstained = int(np.count_nonzero(~has_legal))
    matched = int(np.count_nonzero(has_legal & (ref_arr == f32_codes)))
    changed = int(np.count_nonzero(has_legal & (ref_arr != f32_codes)))
    if matched + changed + abstained != rows:
        raise RuntimeError("decision accounting mismatch")

    return {
        "rows": int(rows),
        "matched": matched,
        "changed": changed,
        "abstained": abstained,
        "max_abs_error": max_abs_error,
        "near_ties": int(near_ties),
        "min_margin": None if min_margin is None else float(min_margin),
        "reference_sha256": sha256(ref_codes).hexdigest(),
        "float32_sha256": sha256(f32_codes.tobytes()).hexdigest(),
    }

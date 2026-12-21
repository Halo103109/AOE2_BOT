"""Read and verify the three frozen production policies as quantized integer actors.

The repository has no ``.gitattributes`` file and stores the three ``policy.json``
files with LF line endings in the git index. Normalizing CRLF (``\\r\\n``) to LF
(``\\n``) before hashing keeps SHA256 verification identical on Windows checkouts
(e.g. ``core.autocrlf=true``) and Linux while still rejecting bare CR or any
content changes.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCALE = 1024
SCORE_LIMIT = 1 << 30
WAIT = 'wait'

POLICIES: dict[str, tuple[str, str]] = {
    'general': (
        'experiments/campaign-v3/policy.json',
        '617453c9a2248060f06d188f5e710fc37a6fa16c9395343417d7fae1ee746673',
    ),
    'crowd': (
        'experiments/crowd-v1/policy.json',
        '6347943066731766adeee80af89b7e7eb472e311832cb5a9b0a1cd07a8b7a3f3',
    ),
    'lines': (
        'experiments/lines-v1/policy.json',
        '0487543b2b0ca9ea6fc54e9f5a059b089b7a44c04d5eed94c937ae6b162dbeb4',
    ),
}


def _normalize_eol(raw: bytes) -> bytes:
    """Normalize CRLF to LF only, matching the LF blobs in the git index."""
    return raw.replace(b'\r\n', b'\n')


def _reject_constant(token: str) -> None:
    raise ValueError(f'non-finite JSON constant: {token}')


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@lru_cache(maxsize=16)
def _parse_features(
    features: tuple[str, ...],
) -> tuple[tuple[tuple[str, int], ...], frozenset[str]]:
    if not features or features[0] != 'bias':
        raise ValueError("features must start with 'bias'")
    if len(set(features)) != len(features):
        raise ValueError('features must be unique')
    tests: list[tuple[str, int]] = []
    for feature in features[1:]:
        field, sep, cut_text = feature.partition('>=')
        if not sep or not field or field != field.strip() or field == 'bias':
            raise ValueError(f'invalid feature predicate: {feature!r}')
        if not cut_text.isascii() or not cut_text.isdigit():
            raise ValueError(f'invalid feature threshold: {feature!r}')
        threshold = int(cut_text)
        if str(threshold) != cut_text:
            raise ValueError(f'non-canonical feature threshold: {feature!r}')
        tests.append((field, threshold))
    return tuple(tests), frozenset(field for field, _ in tests)


def _check_score_bounds(weights: tuple[tuple[int, ...], ...], cols: int) -> None:
    for col in range(cols):
        if sum(abs(row[col]) for row in weights) >= SCORE_LIMIT:
            raise ValueError('scores could overflow a signed goal')


def _quantize_weights(
    raw_weights: object, rows: int, cols: int, scale: int
) -> tuple[tuple[int, ...], ...]:
    if not isinstance(raw_weights, list) or len(raw_weights) != rows:
        raise ValueError('bad weight matrix row count')
    quantized: list[tuple[int, ...]] = []
    for row in raw_weights:
        if not isinstance(row, list) or len(row) != cols:
            raise ValueError('bad weight matrix column count')
        q_row: list[int] = []
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError('weight must be a finite number')
            try:
                scaled = float(value) * scale
            except OverflowError as exc:
                raise ValueError('weight overflows float') from exc
            if not math.isfinite(scaled):
                raise ValueError('weight must be finite')
            q_row.append(round(scaled))
        quantized.append(tuple(q_row))
    result = tuple(quantized)
    _check_score_bounds(result, cols)
    return result


@dataclass(frozen=True)
class Actor:
    mode: str
    sha256: str
    features: tuple[str, ...]
    actions: tuple[str, ...]
    weights: tuple[tuple[int, ...], ...]
    scale: int

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or not self.mode:
            raise ValueError('mode must be a non-empty string')
        if not isinstance(self.sha256, str) or not self.sha256:
            raise ValueError('sha256 must be a non-empty string')
        if not _is_strict_int(self.scale) or self.scale != SCALE:
            raise ValueError(f'scale must be {SCALE}')
        if not isinstance(self.features, tuple) or not all(
            isinstance(f, str) for f in self.features
        ):
            raise ValueError('features must be a tuple of strings')
        _parse_features(self.features)
        if (
            not isinstance(self.actions, tuple)
            or not self.actions
            or not all(isinstance(a, str) and a for a in self.actions)
        ):
            raise ValueError('actions must be a non-empty tuple of strings')
        if len(set(self.actions)) != len(self.actions):
            raise ValueError('actions must be unique')
        if WAIT not in self.actions:
            raise ValueError(f'actions must contain {WAIT!r}')
        if not isinstance(self.weights, tuple) or len(self.weights) != len(self.features):
            raise ValueError('weights row count must match features')
        cols = len(self.actions)
        for row in self.weights:
            if not isinstance(row, tuple) or len(row) != cols:
                raise ValueError('weights column count must match actions')
            if any(not _is_strict_int(v) for v in row):
                raise ValueError('quantized weights must be ints')
        _check_score_bounds(self.weights, cols)

    def scores(self, observed: dict[str, int]) -> tuple[int, ...]:
        if not isinstance(observed, Mapping):
            raise ValueError('observed must be a mapping')
        tests, fields = _parse_features(self.features)
        keys = observed.keys()
        if keys != fields:
            missing = sorted(fields - keys)
            extra = sorted(repr(k) for k in keys - fields)
            raise ValueError(f'observed keys mismatch (missing={missing}, extra={extra})')
        for key in fields:
            value = observed[key]
            if not _is_strict_int(value) or value < 0:
                raise ValueError(f'observed[{key!r}] must be a non-negative int')
        totals = list(self.weights[0])
        for (field, threshold), row in zip(tests, self.weights[1:]):
            if observed[field] >= threshold:
                for i, weight in enumerate(row):
                    totals[i] += weight
        return tuple(totals)

    def choose(self, observed: dict[str, int], legal: set[str]) -> str:
        if not isinstance(legal, (set, frozenset)):
            raise ValueError('legal must be a set of action names')
        if any(not isinstance(action, str) for action in legal):
            raise ValueError('legal actions must be strings')
        unknown = legal - set(self.actions)
        if unknown:
            raise ValueError(f'unknown legal actions: {sorted(unknown)!r}')
        if WAIT not in legal:
            raise ValueError(f'legal actions must include {WAIT!r}')
        scores = self.scores(observed)
        best_action: str | None = None
        best_score: int | None = None
        for action, score in zip(self.actions, scores):
            if action in legal and (best_score is None or score > best_score):
                best_action = action
                best_score = score
        if best_action is None:
            raise ValueError('no legal action available')
        return best_action


def _parse_policy(mode: str, raw: bytes, expected_sha256: str) -> Actor:
    if not isinstance(raw, bytes):
        raise ValueError('policy content must be bytes')
    normalized = _normalize_eol(raw)
    digest = sha256(normalized).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f'policy digest mismatch for {mode}: {digest}')
    try:
        text = normalized.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise ValueError('policy is not valid UTF-8') from exc
    try:
        spec = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError('policy is not valid JSON') from exc
    if not isinstance(spec, dict):
        raise ValueError('policy root must be a JSON object')
    for key in ('scale', 'features', 'actions', 'weights'):
        if key not in spec:
            raise ValueError(f'policy missing required field: {key}')
    scale = spec['scale']
    if not _is_strict_int(scale) or scale != SCALE:
        raise ValueError(f'unexpected policy scale: {scale!r}')
    raw_features = spec['features']
    raw_actions = spec['actions']
    if not isinstance(raw_features, list) or not all(isinstance(f, str) for f in raw_features):
        raise ValueError('policy features must be a list of strings')
    if not isinstance(raw_actions, list) or not all(isinstance(a, str) for a in raw_actions):
        raise ValueError('policy actions must be a list of strings')
    features = tuple(raw_features)
    actions = tuple(raw_actions)
    _parse_features(features)
    weights = _quantize_weights(spec['weights'], len(features), len(actions), scale)
    return Actor(
        mode=mode,
        sha256=digest,
        features=features,
        actions=actions,
        weights=weights,
        scale=scale,
    )


def load_actor(mode: str) -> Actor:
    if not isinstance(mode, str) or mode not in POLICIES:
        raise ValueError(f'unsupported policy mode: {mode!r}')
    rel_path, expected_sha256 = POLICIES[mode]
    raw = (ROOT / rel_path).read_bytes()
    return _parse_policy(mode, raw, expected_sha256)

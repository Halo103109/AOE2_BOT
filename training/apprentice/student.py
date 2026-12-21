"""Pure-stdlib inference for one-topic apprentice MLPs (schema apprentice.mlp.v1).

z = (x - mean) / scale, h = relu(w1 @ z + b1), logits = w2 @ h + b2.
No training, no disk access, no numpy. Every call validates its inputs in full.
"""
import math

SCHEMA = "apprentice.mlp.v1"
FIELDS = ("schema", "topic", "features", "actions", "mean", "scale", "w1", "b1", "w2", "b2")
MAX_F, MAX_H, MAX_A = 256, 256, 64
RESERVED = frozenset(("topic", "group", "legal", "label"))  # teaching-row keys, never features


def _number(value, where):
    if type(value) not in (int, float):
        raise TypeError(f"{where} must be int or float, got {type(value).__name__}")
    try:
        if math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"{where} must be a finite number")


def _list(value, where):
    if type(value) is not list:
        raise TypeError(f"{where} must be a list, got {type(value).__name__}")
    return value


def _names(value, where, limit):
    _list(value, where)
    if not 1 <= len(value) <= limit:
        raise ValueError(f"{where} needs 1..{limit} entries, got {len(value)}")
    seen = set()
    for i, name in enumerate(value):
        if type(name) is not str or not name:
            raise ValueError(f"{where}[{i}] must be a non-empty string")
        if name in seen:
            raise ValueError(f"{where} repeats {name!r}")
        seen.add(name)
    return value


def _vector(value, size, where):
    if len(_list(value, where)) != size:
        raise ValueError(f"{where} has length {len(value)}, expected {size}")
    return [_number(v, f"{where}[{i}]") for i, v in enumerate(value)]


def _matrix(value, rows, cols, where):
    if len(_list(value, where)) != rows:
        raise ValueError(f"{where} has {len(value)} rows, expected {rows}")
    return [_vector(row, cols, f"{where}[{i}]") for i, row in enumerate(value)]


def _parse(model):
    if type(model) is not dict:
        raise TypeError(f"model must be a dict, got {type(model).__name__}")
    missing = [k for k in FIELDS if k not in model]
    extra = sorted(repr(k) for k in model if k not in FIELDS)
    if missing or extra:
        raise ValueError(f"model fields: missing {missing}, unexpected [{', '.join(extra)}]")
    if model["schema"] != SCHEMA or type(model["schema"]) is not str:
        raise ValueError(f"schema must be {SCHEMA!r}")
    if type(model["topic"]) is not str or not model["topic"]:
        raise ValueError("topic must be a non-empty string")
    features = _names(model["features"], "features", MAX_F)
    leaked = sorted(RESERVED.intersection(features))
    if leaked:
        raise ValueError(f"features must not include row keys {leaked}")
    actions = _names(model["actions"], "actions", MAX_A)
    hidden = len(_list(model["w1"], "w1"))
    if not 1 <= hidden <= MAX_H:
        raise ValueError(f"w1 needs 1..{MAX_H} rows, got {hidden}")
    f, a = len(features), len(actions)
    mean = _vector(model["mean"], f, "mean")
    scale = _vector(model["scale"], f, "scale")
    for i, s in enumerate(scale):
        if s <= 0:
            raise ValueError(f"scale[{i}] must be positive")
    w1 = _matrix(model["w1"], hidden, f, "w1")
    b1 = _vector(model["b1"], hidden, "b1")
    w2 = _matrix(model["w2"], a, hidden, "w2")
    b2 = _vector(model["b2"], a, "b2")
    return features, actions, mean, scale, w1, b1, w2, b2


def check(model):
    """Return None for a valid model; raise TypeError or ValueError otherwise."""
    _parse(model)


def _inputs(features, x):
    if type(x) is not dict:
        raise TypeError(f"x must be a dict, got {type(x).__name__}")
    for key in x:
        if type(key) is not str:
            raise TypeError(f"x key {key!r} must be a string")
    missing = [k for k in features if k not in x]
    extra = sorted(set(x).difference(features))
    if missing or extra:
        raise ValueError(f"x features: missing {missing}, unexpected {extra}")
    for key in features:
        if type(x[key]) is not int:
            raise TypeError(f"x[{key!r}] must be a plain int, got {type(x[key]).__name__}")
    return [_number(x[key], f"x[{key!r}]") for key in features]


def _finite(values, where):
    for i, v in enumerate(values):
        if not math.isfinite(v):
            raise OverflowError(f"numeric overflow in {where}[{i}]")
    return values


def _affine(weights, bias, inputs, where):
    out = []
    for i, (row, b) in enumerate(zip(weights, bias)):
        try:
            out.append(math.fsum([w * v for w, v in zip(row, inputs)] + [b]))
        except (OverflowError, ValueError):
            raise OverflowError(f"numeric overflow in {where}[{i}]") from None
    return _finite(out, where)


def scores(model, x):
    """Map every model action to its finite float logit (no softmax)."""
    features, actions, mean, scale, w1, b1, w2, b2 = _parse(model)
    z = _finite([(v - m) / s for v, m, s in zip(_inputs(features, x), mean, scale)], "z")
    h = [max(0.0, t) for t in _affine(w1, b1, z, "hidden")]
    return dict(zip(actions, _affine(w2, b2, h, "logits")))


def predict(model, x, legal):
    """Best legal action; exact ties go to the earliest action in model order."""
    table = scores(model, x)
    allowed = set(_names(legal, "legal", MAX_A))
    unknown = [name for name in legal if name not in table]
    if unknown:
        raise ValueError(f"legal actions not in model: {unknown}")
    best = None
    for name, value in table.items():
        if name in allowed and (best is None or value > table[best]):
            best = name
    return best

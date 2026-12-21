"""Preflight and load the five local XS networks and Goal layouts."""
from __future__ import annotations

from hashlib import sha256
import json, math, os, stat
from pathlib import Path

from tools import xs_bridge, xs_inputs
from training.apprentice import student

TOPICS = ("E03", "E04", "cavalry", "siege", "naval")
SCHEMA = "ab.xs.networks.v1"
MANIFEST = Path(__file__).resolve().parents[1] / "experiments" / "teachers" / "ab-xs-networks-062.json"
MAX_XS = MAX_JSON = 1 << 20
WRITABLE = range(xs_inputs.FEATURE_GOALS, xs_bridge.RAW + student.MAX_F)
_HEX = frozenset("0123456789abcdef")
_OPEN = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)


def _same(a: object, b: object) -> bool:
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return (len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))) if type(a) is list else a == b


def _plain(path: Path, directory: bool = False) -> os.stat_result:
    info = path.lstat()
    if not (stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"expected an ordinary local path: {path}")
    return info


def _read(path: Path, limit: int, exact: int | None = None, root_real: Path | None = None) -> bytes:
    info = _plain(path)
    if root_real is not None and path.resolve(strict=True).parent != root_real:
        raise ValueError(f"path escapes root directory: {path}")
    if info.st_size > limit or (exact is not None and info.st_size != exact):
        raise ValueError(f"unexpected size for {path.name}: {info.st_size}")
    with os.fdopen(os.open(path, _OPEN), "rb") as stream:
        finfo = os.fstat(stream.fileno())
        if not stat.S_ISREG(finfo.st_mode) or (finfo.st_dev, finfo.st_ino) != (info.st_dev, info.st_ino):
            raise ValueError(f"path changed while opening: {path}")
        data = stream.read((limit if exact is None else exact) + 1)
    if len(data) > limit or (exact is not None and len(data) != exact):
        raise ValueError(f"unexpected byte count for {path.name}: {len(data)}")
    return data


def _json(raw: bytes, label: str, ascii_only: bool = False) -> dict:
    def unique(pairs):
        if len(obj := dict(pairs)) != len(pairs):
            raise ValueError(f"{label}: duplicate JSON key")
        return obj
    def finite(text):
        if not math.isfinite(val := float(text)):
            raise ValueError(f"{label}: non-finite JSON number: {text}")
        return val
    try:
        data = json.loads(raw.decode("ascii" if ascii_only else "utf-8"),
                          parse_constant=finite, parse_float=finite, object_pairs_hook=unique)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label}: invalid JSON") from exc
    if type(data) is not dict:
        raise ValueError(f"{label}: expected JSON object")
    return data


def _manifest() -> dict[str, dict]:
    path = Path(MANIFEST)
    data = _json(_read(path, MAX_JSON), path.name)
    nets = data.get("networks")
    if data.get("schema") != SCHEMA or type(nets) is not dict or set(nets) != set(TOPICS):
        raise ValueError("invalid network manifest")
    for t in TOPICS:
        e = nets[t]
        if type(e) is not dict or any(type(e.get(k)) is not str or len(e[k]) != 64 or not set(e[k]) <= _HEX
                                      for k in ("xs_sha256", "mapping_sha256")):
            raise ValueError(f"{t}: invalid manifest sha256")
        xs_b, inp, act, raw_n, cnt = (e.get(k) for k in ("xs_bytes", "inputs", "actions", "raw_inputs", "features"))
        if (type(xs_b) is not int or not 0 < xs_b <= MAX_XS or type(inp) is not int or not 1 <= inp <= student.MAX_F
                or type(act) is not int or not 1 <= act <= student.MAX_A
                or type(raw_n) is not int or not 0 <= raw_n <= student.MAX_F
                or type(cnt) is not dict or set(cnt) != {"raw", "missing", "legal"}
                or any(type(v) is not int or v < 0 for v in cnt.values()) or sum(cnt.values()) != inp):
            raise ValueError(f"{t}: invalid manifest counts or bounds")
    return {t: nets[t] for t in TOPICS}


def _layout(topic: str, data: dict, entry: dict) -> dict:
    feats, acts = data.get("features"), data.get("actions")
    if (type(feats) is not list or type(acts) is not list
            or any(type(r) is not dict or type(r.get("name")) is not str for r in feats + acts)):
        raise ValueError(f"{topic}: malformed features or actions")
    f_names, a_names = [r["name"] for r in feats], [r["name"] for r in acts]
    f_n, a_n = len(f_names), len(a_names)
    expected = xs_bridge.describe(dict(schema=student.SCHEMA, topic=topic, features=f_names, actions=a_names,
                                       mean=[0.0] * f_n, scale=[1.0] * f_n, w1=[[0.0] * f_n], b1=[0.0],
                                       w2=[[0.0] for _ in a_names], b2=[0.0] * a_n))
    if (not _same(data, expected) or f_n != entry["inputs"] or a_n != entry["actions"]
            or len(data["raw_inputs"]) != entry["raw_inputs"] or not _same(data["counts"], entry["features"])):
        raise ValueError(f"{topic}: Goal layout or counts mismatch")
    goals = [r["goal"] for r in feats + acts + data["raw_inputs"]] + [data["result_goal"], data["stage_goal"]]
    if len(set(goals)) != len(goals) or any(g not in WRITABLE for g in goals):
        raise ValueError(f"{topic}: Goal overlap or out of bounds")
    return data


def load(folder: Path) -> tuple[dict[str, bytes], dict[str, dict]]:
    raw = os.fspath(folder)
    if type(raw) is not str:
        raise TypeError("folder must be a text path")
    if not raw.strip() or "\x00" in raw:
        raise ValueError("folder must be a non-empty path")
    root = Path(raw)
    _plain(root, directory=True)
    root_real, entries = root.resolve(strict=True), _manifest()
    sources, layouts = {}, {}
    for t in TOPICS:
        e = entries[t]
        xs = _read(root / f"{t}.xs", MAX_XS, e["xs_bytes"], root_real)
        blob = _read(root / f"{t}.goals.json", MAX_JSON, root_real=root_real)
        if sha256(xs).hexdigest() != e["xs_sha256"] or sha256(blob).hexdigest() != e["mapping_sha256"]:
            raise ValueError(f"{t}: sha256 mismatch")
        sources[t], layouts[t] = xs, _layout(t, _json(blob, f"{t}.goals.json", True), e)
    return sources, layouts

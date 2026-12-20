"""Separate seat exports from the private, reproducible joint-input recording."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

import sim
from sim import Order, Rules

from .actions import require
from .environment import Environment, _Batch, _game, _name

# Explicit allow-list: every sim module the runtime imports (World pulls in systems.py and
# the optional modules it dispatches; rules loads civilizations.py for extended rules) and the
# JSON read by the default rules and match mode. Nothing else is copied.
_SIM = (
    "__init__.py",
    "arena.py",
    "battlefield.py",
    "civilizations.py",
    "combat.py",
    "construction.py",
    "dropoff.py",
    "economy.py",
    "endgame.py",
    "exchange.py",
    "growth.py",
    "harvest.py",
    "islands.py",
    "landscape.py",
    "map.py",
    "match.py",
    "model.py",
    "native/__init__.py",
    "native/engine.py",
    "objectives.py",
    "openings.json",
    "passage.py",
    "progression.py",
    "reference.json",
    "relations.py",
    "rules.py",
    "run.py",
    "scenario.py",
    "settlement.py",
    "systems.py",
    "world.py",
)
_ENV = (
    "__init__.py",
    "__main__.py",
    "actions.py",
    "archive.py",
    "environment.py",
    "arena.json",
    "islands.json",
    "match.json",
    "collect.ipynb",
)


def _source(*, code_only=False):
    groups = (
        ("sim", Path(sim.__file__).parent, _SIM),
        ("training/sim_env", Path(__file__).parent, _ENV),
    )
    return {
        f"source/{group}/{name}": (root / name).read_text(encoding="utf8").encode()
        for group, root, names in groups
        for name in names
        if not code_only or name.endswith(".py")
    }


def _encode(data):
    # Insertion order can affect build-order and research tie breaks.
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def _hash(raw):
    return sha256(raw).hexdigest()


# A long-lived notebook can outlive edits to its imported Python files.
_IMPORTED = {name: _hash(raw) for name, raw in _source(code_only=True).items()}


def _pinned_source():
    current = _source()
    require(
        all(_hash(current[name]) == value for name, value in _IMPORTED.items()),
        "Python sources changed after import, restart the interpreter",
    )
    return current


def _views(episode, seat):
    for transition in episode.trajectory(seat):
        yield _encode(asdict(transition))


def export_seat(episode, seat, path):
    """The trainer receives only this file. Do not give it the private bundle."""
    episode.trajectory(seat)  # validate access even for a zero-step replay
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    with path.open("xb") as target:
        for row in _views(episode, seat):
            target.write(row)
            digest.update(row)
    return digest.hexdigest()


def _definition(env):
    def roles(templates):
        return [[k, _name(templates[k])] for k in sorted(templates)]

    return _encode(
        dict(
            schema="sim.env.setup.v1",
            definition=env._definition,
            agents=env.agents,
            opponents=roles(env._opponents),
            teachers=roles(env._teachers),
        )
    )


def _commands(batch):
    def orders(items):
        return [[k, [asdict(o) for o in items[k]]] for k in sorted(items)]

    return _encode(
        dict(orders=orders(batch.orders), teachers=orders(batch.teachers), receipts=batch.receipts)
    )


def _fingerprint(env, files):
    seat_files = {}
    for k in env.agents:
        digest = sha256()
        for row in _views(env, k):
            digest.update(row)
        seat_files[str(k)] = digest.hexdigest()
    return dict(
        schema="sim.env.private.v1",
        source="sim",
        calibrated=False,
        native_trials=0,
        steps=env.steps,
        tick=env._world.tick,
        terminated=env.terminated,
        truncated=env.truncated,
        world=env._world.checksum(),
        seat_sha256=seat_files,
        files=files,
    )


def save_private(env, directory):
    """Archive commands, not live Python objects. Write the manifest last."""
    directory = Path(directory)
    source = _pinned_source()
    directory.mkdir(parents=True, exist_ok=False)
    files = {}

    def put(name, stream):
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256()
        with path.open("xb") as target:
            for part in stream:
                target.write(part)
                digest.update(part)
        files[name] = digest.hexdigest()

    for name, data in source.items():
        put(name, (data,))
    put("setup.json", (_definition(env),))
    put("decisions.jsonl", (_commands(batch) for batch in env._batches))
    require(source == _source(), "simulator changed during export")
    report = _fingerprint(env, files)
    with (directory / "manifest.json").open("xb") as target:
        target.write(_encode(report))
    return report


def _stub(view):
    raise ValueError("custom policies must be replayed from their recorded data")


def _restore(doc):
    def policies(roles):
        return {k: _stub if kind == "callback" else kind for k, kind in roles}

    plan = doc["definition"]
    return Environment(
        _game(plan),
        agents=doc["agents"],
        opponents=policies(doc["opponents"]),
        teachers=policies(doc["teachers"]),
        seed=plan["seed"],
        reverse=plan["reverse"],
        max_steps=plan["max_steps"],
        interval=plan["interval"],
        book=plan["book"],
        rules=Rules.from_dict(plan["rules"]),
    )


def _read_batch(row):
    def parse(orders):
        for item in orders:
            if item["point"] is not None:
                item["point"] = tuple(item["point"])
            yield Order(**item)

    def mapping(key):
        return {seat: tuple(parse(orders)) for seat, orders in row[key]}

    return _Batch(mapping("orders"), mapping("teachers"), tuple(row["receipts"]))


@dataclass(frozen=True, slots=True)
class Replay:
    """Read-only reconstitution, not a resumable Python policy."""

    agents: tuple
    steps: int
    terminated: bool
    truncated: bool
    _history: tuple

    def trajectory(self, seat):
        require(type(seat) is int and seat in self.agents, "not a learning seat")
        return self._history[self.agents.index(seat)]


def replay(directory):
    """Use installed code only. Verify the pinned sources without importing the copies."""
    root = Path(directory).resolve(strict=True)

    def checked(name):
        path = root / name
        require(path.resolve(strict=True) == path and path.is_file(), "unexpected archive path")
        return path

    header = checked("manifest.json").read_bytes()
    manifest = json.loads(header)
    require(manifest.get("schema") == "sim.env.private.v1", "unsupported archive schema")
    files = manifest["files"]
    source = _pinned_source()
    require(set(files) == set(source) | {"setup.json", "decisions.jsonl"}, "unknown archive members")
    for name, expected in source.items():
        require(
            _hash(expected) == files[name] and checked(name).read_bytes() == expected,
            "source version mismatch: " + name,
        )
    setup = checked("setup.json").read_bytes()
    require(_hash(setup) == files["setup.json"], "setup hash mismatch")
    env = _restore(json.loads(setup))
    require(_definition(env) == setup, "setup changed during decoding")
    digest = sha256()
    with checked("decisions.jsonl").open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            batch = _read_batch(json.loads(raw))
            env._advance({k: batch.orders[k] for k in env.active}, recorded=batch)
            require(_commands(env._batches[-1]) == raw, "joint actions or receipts disagree")
    require(digest.hexdigest() == files["decisions.jsonl"], "decision log hash mismatch")
    require(_encode(_fingerprint(env, files)) == header, "world or seat trajectory mismatch")
    return Replay(
        env.agents,
        env.steps,
        env.terminated,
        env.truncated,
        tuple(env.trajectory(k) for k in env.agents),
    )

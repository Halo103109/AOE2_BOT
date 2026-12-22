"""Paired match schedule with fixed teammates and mirrored sides.

``plan`` lays out strictly paired games for comparing a ``candidate`` AI with
a ``reference`` AI.  Every block holds exactly two games, one per arm, which
differ only in the player at the tested ``slot``; map, seed, teammates and
enemies stay identical.

* 1v1 (single-element lineup): the tested AI plays slot 1 and, after a side
  swap, slot 2; each seat is one block.
* 2v2 (two-element lineup): teams are seated consecutively, slots (1, 2)
  against (3, 4).  For each fixed teammate the tested slot rotates through
  1..4 once, so the tested AI changes side and takes both positions inside
  its team.  The teammate sits on the other slot of the same team and the
  enemies keep their given order on the other team.

Games are keyed by position, so a teammate or enemy may share a name with
the reference or candidate AI.  The output is a schedule only: it carries no
result fields, and ``validate`` rejects any game that does, so a planned game
is never counted as a played one.  Nothing here starts the game or a GUI.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import json

ARMS = ("reference", "candidate")
KEYS = frozenset({"block", "arm", "map", "seed", "slot", "players", "teams"})
TEAMS = {2: (1, 2), 4: (1, 1, 2, 2)}


def _sequence(value: object, name: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(
        value, (str, bytes, bytearray, memoryview)
    ):
        raise TypeError(f"{name} must be an ordered sequence")
    return value


def _ident(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value:
        raise ValueError(f"{name} must be a non-empty string")
    return str.__str__(value)


def _seed(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)


def _distinct(items: Sequence[object], name: str) -> None:
    repeated = [item for item, count in Counter(items).items() if count > 1]
    if repeated:
        raise ValueError(f"{name} repeats {repeated[0]!r}")


def _teammate(slot: int) -> int:
    return slot + 1 if slot % 2 else slot - 1


def _block(
    map_: str, seed: int, slot: int, enemies: Sequence[str], ally: str | None
) -> str:
    key: list[object] = ["1v1" if ally is None else "2v2", map_, seed, slot]
    key.append(list(enemies))
    if ally is not None:
        key.append(ally)
    return "pair:" + json.dumps(key, ensure_ascii=True, separators=(",", ":"))


def _seat(
    tested: str, slot: int, enemies: Sequence[str], ally: str | None
) -> list[str]:
    if ally is None:
        return [tested, enemies[0]] if slot == 1 else [enemies[0], tested]
    own = [tested, ally] if slot % 2 else [ally, tested]
    return own + list(enemies) if slot <= 2 else list(enemies) + own


def plan(
    *,
    reference: str,
    candidate: str,
    opponents: Sequence[Sequence[str]],
    maps: Sequence[str],
    seeds: Sequence[int],
    allies: Sequence[str] = (),
) -> list[dict[str, object]]:
    """Return the paired schedule as a list of game dicts."""
    reference = _ident(reference, "reference")
    candidate = _ident(candidate, "candidate")
    if reference == candidate:
        raise ValueError("reference and candidate must differ")

    map_list = [_ident(m, "map") for m in _sequence(maps, "maps")]
    seed_list = [_seed(s, "seed") for s in _sequence(seeds, "seeds")]
    ally_list = [_ident(a, "ally") for a in _sequence(allies, "allies")]
    lineups: list[tuple[str, ...]] = []
    for lineup in _sequence(opponents, "opponents"):
        enemies = tuple(_ident(e, "enemy") for e in _sequence(lineup, "lineup"))
        if len(enemies) not in (1, 2):
            raise ValueError("each lineup must hold one or two enemies")
        lineups.append(enemies)
    for items, name in (
        (map_list, "maps"),
        (seed_list, "seeds"),
        (lineups, "opponents"),
    ):
        if not items:
            raise ValueError(f"{name} must not be empty")
        _distinct(items, name)
    _distinct(ally_list, "allies")
    team_play = any(len(lineup) == 2 for lineup in lineups)
    if team_play and not ally_list:
        raise ValueError("2v2 lineups need at least one fixed teammate")
    if ally_list and not team_play:
        raise ValueError("allies given but no 2v2 lineup uses them")

    games: list[dict[str, object]] = []
    for map_ in map_list:
        for seed in seed_list:
            for enemies in lineups:
                if len(enemies) == 1:
                    configs = [(None, (1, 2))]
                else:
                    configs = [(ally, (1, 2, 3, 4)) for ally in ally_list]
                for ally, slots in configs:
                    for slot in slots:
                        block = _block(map_, seed, slot, enemies, ally)
                        for arm, tested in zip(ARMS, (reference, candidate)):
                            players = _seat(tested, slot, enemies, ally)
                            games.append(
                                {
                                    "block": block,
                                    "arm": arm,
                                    "map": map_,
                                    "seed": seed,
                                    "slot": slot,
                                    "players": players,
                                    "teams": list(TEAMS[len(players)]),
                                }
                            )
    validate(games)
    return games


def _check_game(game: object, index: int) -> None:
    where = f"game {index}"
    if not isinstance(game, dict):
        raise TypeError(f"{where} must be a dict")
    keys = set(game)
    if keys != KEYS:
        extra = sorted(map(str, keys - KEYS))
        missing = sorted(KEYS - keys)
        raise ValueError(
            f"{where} must hold exactly the planned fields"
            f" (extra {extra}, missing {missing})"
        )
    block = game["block"]
    if not isinstance(block, str) or not block:
        raise ValueError(f"{where} block must be a non-empty string")
    if game["arm"] not in ARMS or not isinstance(game["arm"], str):
        raise ValueError(f"{where} arm must be 'reference' or 'candidate'")
    _ident(game["map"], f"{where} map")
    _seed(game["seed"], f"{where} seed")
    players = game["players"]
    if not isinstance(players, list):
        raise TypeError(f"{where} players must be a list")
    for player in players:
        _ident(player, f"{where} player")
    if len(players) not in TEAMS:
        raise ValueError(f"{where} must seat two (1v1) or four (2v2) players")
    teams = game["teams"]
    if not isinstance(teams, list) or any(
        isinstance(t, bool) or not isinstance(t, int) for t in teams
    ):
        raise TypeError(f"{where} teams must be a list of ints")
    if tuple(teams) != TEAMS[len(players)]:
        raise ValueError(
            f"{where} teams must be {list(TEAMS[len(players)])}"
            " (consecutive sides, each with a teammate in 2v2)"
        )
    slot = game["slot"]
    if isinstance(slot, bool) or not isinstance(slot, int):
        raise TypeError(f"{where} slot must be an int")
    if not 1 <= slot <= len(players):
        raise ValueError(f"{where} slot is outside the seated players")


def _config(game: dict[str, object]) -> tuple[tuple[str, ...], str | None]:
    """Enemy lineup and teammate of the tested slot, read by position."""
    players: list[str] = game["players"]  # type: ignore[assignment]
    slot: int = game["slot"]  # type: ignore[assignment]
    if len(players) == 2:
        return (players[2 - slot],), None
    enemies = tuple(players[2:] if slot <= 2 else players[:2])
    return enemies, players[_teammate(slot) - 1]


def validate(games: object) -> None:
    """Raise unless ``games`` is a complete, strictly paired schedule."""
    if not isinstance(games, list):
        raise TypeError("games must be a list")
    if not games:
        raise ValueError("games must not be empty")
    for index, game in enumerate(games):
        _check_game(game, index)

    seen: set[tuple[object, ...]] = set()
    for game in games:
        key = (
            game["map"],
            game["seed"],
            game["slot"],
            tuple(game["players"]),
        )
        if key in seen:
            raise ValueError(f"duplicate game in block {game['block']!r}")
        seen.add(key)

    blocks: dict[str, list[dict[str, object]]] = defaultdict(list)
    for game in games:
        blocks[game["block"]].append(game)

    tested: dict[str, set[str]] = {arm: set() for arm in ARMS}
    groups: dict[tuple[object, ...], list[int]] = defaultdict(list)
    for block, pair in blocks.items():
        if sorted(g["arm"] for g in pair) != sorted(ARMS):
            raise ValueError(
                f"block {block!r} must hold one reference and one candidate game"
            )
        ref, cand = sorted(pair, key=lambda g: ARMS.index(g["arm"]))
        for field in ("map", "seed", "slot", "teams"):
            if ref[field] != cand[field]:
                raise ValueError(f"block {block!r} games differ in {field}")
        slot = ref["slot"]
        if len(ref["players"]) != len(cand["players"]):
            raise ValueError(f"block {block!r} games seat different counts")
        changed = [
            i + 1
            for i, (a, b) in enumerate(zip(ref["players"], cand["players"]))
            if a != b
        ]
        if changed != [slot]:
            raise ValueError(
                f"block {block!r} must change exactly the tested slot {slot},"
                f" changed {changed}"
            )
        enemies, ally = _config(ref)
        if block != _block(ref["map"], ref["seed"], slot, enemies, ally):
            raise ValueError(f"block {block!r} does not match its game layout")
        for game in pair:
            tested[game["arm"]].add(game["players"][slot - 1])
        groups[(ref["map"], ref["seed"], enemies, ally)].append(slot)

    for arm in ARMS:
        if len(tested[arm]) != 1:
            raise ValueError(
                f"{arm} arm must seat one AI at the tested slot,"
                f" found {sorted(tested[arm])}"
            )
    if tested["reference"] == tested["candidate"]:
        raise ValueError("reference and candidate arms seat the same AI")

    for (map_, seed, enemies, ally), slots in groups.items():
        want = [1, 2] if ally is None else [1, 2, 3, 4]
        if sorted(slots) != want:
            raise ValueError(
                f"map {map_!r} seed {seed} lineup {list(enemies)}"
                f" must rotate the tested slot through {want}, got {sorted(slots)}"
            )
    maps = {key[0] for key in groups}
    seeds = {key[1] for key in groups}
    configs = {key[2:] for key in groups}
    if len(groups) != len(maps) * len(seeds) * len(configs):
        raise ValueError(
            "every map and seed must play every lineup and teammate"
        )

"""Read aggregate counters from a local DE #188329 single-player save.

A save captures one instant, not the match result. No player names, orders or
map data are returned. The attribute indices follow the installed Constants.xs.
See docs/native-056-results.md for the observed binary layout and limitations.
"""
import argparse
from dataclasses import dataclass
from itertools import islice
import json
import math
from pathlib import Path
import re
from statistics import median
import struct
import sys
import zlib

from tools import project_data


# Observed DE save format. Refuse other builds instead of guessing offsets.
BUILD = 188329
HEADER = struct.pack("<8sfII", b"VER 9.4", -1.0, 0x0044E666, BUILD)
ATTRS = struct.Struct("<601f")
BLOCK = struct.pack("<BBIB", 0, 22, 601, 33)
LIMIT = 128 * 1024 * 1024
FIELDS = {
    "food": 0, "wood": 1, "stone": 2, "gold": 3, "age": 6, "relics": 7,
    "kills": 20, "research_count": 21, "exploration": 22,
    "civilian_population": 37, "military_population": 40, "conversions": 41,
    "razings": 43, "research_cost": 99, "relic_income": 100,
    "killed_by_others": 154, "razed_by_others": 155,
    "food_total": 166, "wood_total": 167, "stone_total": 168, "gold_total": 169,
    "razing_value": 172, "villagers_killed_by_ai": 228,
    "villagers_created": 248, "villager_idle_seconds": 250,
}

# Optional S0 land-map diagnostics. These IDs describe the stored object line,
# not its current upgrade. Only include the objects needed by this audit.
BUILDINGS = {562: "lumber_camp", 584: "mining_camp", 68: "mill", 109: "town_center",
             84: "market", 12: "barracks", 87: "archery_range", 101: "stable", 49: "siege_workshop"}
VILLAGERS = {56, 57, 83, 118, 120, 122, 123, 124, 156, 212, 214, 216, 218, 220, 222, 259,
             293, 354, 579, 581, 590, 592}
TROOPS = {38: "knight_line", 1258: "battering_ram"}
OBJECT = struct.Struct("<BBH2xifIIxff")


@dataclass(frozen=True)
class _Object:
    unit: int
    inside: int
    hp: float
    instance: int
    xy: tuple[float, float]


def _objects(data, start, end, player):
    """Look for specific objects, checking both seat and class in that player's block."""
    pattern = re.compile(b"[\x46\x50]" + bytes([player]))  # 70 for units, 80 for buildings
    observed = {}
    for match in pattern.finditer(data, start, end):
        if match.start() + OBJECT.size > end:
            continue
        kind, _, unit, inside, hp, state, instance, x, y = OBJECT.unpack_from(data, match.start())
        if kind == 80 and unit not in BUILDINGS:
            continue
        if kind == 70 and unit not in VILLAGERS and unit not in TROOPS:
            continue
        if not (0 < x < 120 and 0 < y < 120 and 0 < instance < 1_000_000):
            continue
        if not (inside == -1 or 0 < inside < 1_000_000):
            continue
        if not ((state == 2 and 0 < hp <= 10000) or (state == 4 and hp == 0 and unit in TROOPS)):
            continue
        if instance in observed:
            raise ValueError("Ambiguous object in S0 land diagnostics")
        observed[instance] = _Object(unit, inside, hp, instance, (x, y))
    return list(observed.values())


def _land_details(objects, slots, population):
    """Report counts and straight-line distances, without map coordinates."""
    workers = [o for o in objects if o.unit in VILLAGERS]
    centers = {o.instance: o.xy for o in objects if o.unit == 109}
    if len(workers) != population or not centers:
        raise ValueError("Villager count or town center missing in S0 land diagnostics")
    garrisoned = [o for o in workers if o.inside in centers]
    if any(o.xy != centers[o.inside] for o in garrisoned):
        raise ValueError("Inconsistent garrison position")
    buildings = {name: sorted(round(o.hp, 2) for o in objects if o.unit == uid)
                 for uid, name in BUILDINGS.items()}
    gathering = {}
    for job, units, camp in (("wood", (123, 218), 562), ("gold", (579, 581), 584),
                            ("stone", (124, 220), 584)):
        drops = [o.xy for o in objects if o.unit in (109, camp)]
        distances = [min(math.dist(w.xy, pt) for pt in drops)
                     for w in workers if w.unit in units and w.inside == -1]
        if distances:
            gathering[job] = dict(count=len(distances), median=round(median(distances), 2),
                                  maximum=round(max(distances), 2))
    targets = []
    for slot, others in enumerate(slots, 1):
        if others is objects:
            continue
        tcs = [o.xy for o in others if o.unit == 109]
        if not tcs:
            continue
        units = [dict(unit=TROOPS[o.unit], hp=round(o.hp, 2),
                      distance=round(min(math.dist(o.xy, pt) for pt in tcs), 2))
                 for o in objects if o.unit in TROOPS]
        targets.append(dict(slot=slot, units=units))
    return dict(building_hp=buildings, villagers_in_tc=len(garrisoned),
                dropoff_distance=gathering, nearest_tc_by_other_slot=targets)


def _clock(data, gaia, seats):
    """Require the restore clock and an independent simulation tick to agree."""
    # Player block starts with two bytes, two diplomacy arrays and five bytes
    # before the name length. A variable number of 27-byte particles precedes
    # its 4-byte identifier. The clock is rounded down to whole seconds.
    players = seats + 1
    fixed = gaia - 9 - 5 * players - 12
    if fixed < 0:
        raise ValueError("Missing Gaia prefix")
    restore = set()
    for count in range(min(65536, fixed // 27 + 1)):
        time_ms, stored = struct.unpack_from("<II", data, fixed - count * 27)
        if stored == count and 0 < time_ms <= 0xFFFFFFFF - 999 and time_ms % 1000 == 0:
            restore.add(time_ms)
    if len(restore) != 1:
        raise ValueError("Missing or ambiguous restore time")
    time_ms = restore.pop()
    # Verify world time, previous world time, tick length, and player count.
    # A one-second window can span two different high words.
    times = set()
    for high in {time_ms >> 16, (time_ms + 999) >> 16}:
        pattern = re.compile(re.escape(struct.pack("<H", high)))
        for match in pattern.finditer(data, 2, gaia):
            pos = match.start() - 2
            now, old, delta = struct.unpack_from("<III", data, pos)
            if (time_ms <= now < time_ms + 1000 and now - old == delta
                    and 0 < delta < 1000 and data[pos + 43] == players):
                times.add(now)
    if len(times) != 1:
        raise ValueError("Missing or ambiguous simulation time")
    return times.pop()


def _verify_slot(data, blocks, expected_ai):
    """Check a length-prefixed display label adjacent to the requested player's block."""
    slot, label = expected_ai
    if type(slot) is not int or not 1 <= slot < len(blocks):
        raise ValueError("Expected AI slot is not present")
    if not isinstance(label, str) or not label.strip() or "\0" in label:
        raise ValueError("Invalid expected AI label")
    encoded = label.encode("utf-8")
    end = blocks[slot].start()
    start = end - len(encoded) - 2
    if (len(encoded) >= 65535 or start < blocks[slot-1].end() + ATTRS.size
            or data[start:end] != struct.pack("<H", len(encoded) + 1) + encoded):
        # Never return the actual name or the supplied label, even on mismatch.
        raise ValueError(f"Expected AI label does not match slot {slot}")


def read_snapshot(path, *, land=False, expected_ai=None):
    """Read a specified save only. Fail closed on unexpected or partial layouts."""
    return _snapshot(_load(path), land=land, expected_ai=expected_ai)


def _load(path):
    path = Path(path)
    if path.suffix.lower() != ".aoe2spgame":
        raise ValueError("Expected a single-player .aoe2spgame save")
    if path.stat().st_size > LIMIT:
        raise ValueError("Oversize save")
    decoder = zlib.decompressobj(-15)
    try:
        data = decoder.decompress(path.read_bytes(), LIMIT + 1)
    except zlib.error as exc:
        raise ValueError("Invalid DE save") from exc
    if not decoder.eof or decoder.unused_data or len(data) > LIMIT or not data.startswith(HEADER):
        raise ValueError("Incomplete or unsupported save, expected DE build 188329")
    return data


def _snapshot(data, *, land=False, expected_ai=None):
    blocks = list(islice(re.finditer(re.escape(BLOCK), data), 10))
    seats = len(blocks) - 1
    if (not 1 <= seats <= 8 or blocks[-1].end() + ATTRS.size > len(data)
            or any(a.end() + ATTRS.size > b.start() for a, b in zip(blocks, blocks[1:]))):
        raise ValueError("Unexpected attribute block count or length")
    gaia = blocks[0].start() - 4
    if data[gaia-2:gaia+4] != b"\x05\x00Gaia":
        raise ValueError("Gaia not found before player data")
    if expected_ai is not None:
        _verify_slot(data, blocks, expected_ai)
    tick = _clock(data, gaia, seats)
    rows = [ATTRS.unpack_from(data, m.end()) for m in blocks[1:]]
    counters = []
    for i, row in enumerate(rows, 1):
        if row[6] not in range(4) or not 0 < row[32] <= 1000:
            raise ValueError("Unexpected age or population limit")
        values = {name: round(row[k], 3) for name, k in FIELDS.items()}
        if not all(math.isfinite(x) for x in values.values()):
            raise ValueError("Non-finite player counters")
        kills, losses, kill_values = 0, 0, 0
        for j, other in enumerate(rows, 1):
            if i == j:
                continue
            if (row[300+j] != other[325+i] or row[350+j] != other[375+i]
                    or row[300+j] < 0 or not row[300+j].is_integer()
                    or row[350+j] < 0 or not row[350+j].is_integer()
                    or row[400+j] < 0):
                raise ValueError("Player counters do not reconcile")
            kills += row[300+j]
            losses += row[325+j]
            kill_values += row[400+j]
        if kills > row[20] or losses > row[154] or not math.isfinite(kill_values):
            raise ValueError("Invalid totals")
        counters.append(dict(slot=i, **values, kills_vs_players=int(kills),
                             lost_to_players=int(losses), unit_kill_value=round(kill_values, 3)))
    if land:
        ends = [b.start() for b in blocks[2:]] + [len(data)]
        slots = [_objects(data, m.end() + ATTRS.size, end, player)
                 for player, (m, end) in enumerate(zip(blocks[1:], ends), 1)]
        for row, objects in zip(counters, slots):
            row["land"] = _land_details(objects, slots, row["civilian_population"])
    return dict(kind="checkpoint", build=BUILD, world_ms=tick, players=counters)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--land", action="store_true",
                        help="Also inspect S0's 120 x 120 land map and villager counts")
    parser.add_argument("--expect-ai", nargs=2, metavar=("SLOT", "LABEL"),
                        help="require this exact AI display label in a 1-based slot before archiving")
    parser.add_argument("save", type=Path, nargs="+")
    parser.add_argument("--stdout-only", action="store_true", help="skip local archiving")
    args = parser.parse_args(argv)
    expected = None
    if args.expect_ai is not None:
        slot, label = args.expect_ai
        if not re.fullmatch("[1-8]", slot):
            parser.error("expected AI slot must be 1 through 8")
        expected = (int(slot), label)
    rows = [read_snapshot(p, land=args.land, expected_ai=expected) for p in args.save]
    if not args.stdout_only:
        path = project_data.save_json("matches", "checkpoint", rows)
        print(path, file=sys.stderr)
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

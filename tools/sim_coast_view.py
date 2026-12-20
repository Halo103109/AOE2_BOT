"""Export offline sim.viewer HTML replays for the 5-stage coastal naval chain.

Reuses setup_world, build_policies, and ChainReferee from tools.sim_coast_chain
with sim.viewer's self-contained vector HTML renderer. Preserves the exact
controller cadence and attaches Chinese referee markers only on ticks that
actually triggered.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from sim import Rules, viewer
from tools.sim_coast_chain import (
    DEFAULT_HZ,
    DEFAULT_INTERVAL_S,
    DEFAULT_LIMIT_S,
    VARIANTS,
    ChainConfig,
    ChainReferee,
    build_policies,
    setup_world,
)
from tools.sim_output import write_new_file


def _frame_bytes(frame_data: dict) -> int:
    return len(json.dumps(frame_data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf8"))


def _merge_markers(items: list[tuple[int, str, str]]) -> list[dict]:
    """Merge markers by strictly increasing tick within viewer label/note limits."""
    grouped: dict[int, list[tuple[str, str]]] = {}
    for tick, label, note in items:
        grouped.setdefault(int(tick), []).append((label.strip(), note.strip()))
    return [
        {
            "tick": tick,
            "label": " · ".join(text for text, _ in grouped[tick])[:24].rstrip(" ·"),
            "note": " ".join(text for _, text in grouped[tick])[:96].strip(),
        }
        for tick in sorted(grouped)
    ]


def build_markers(summary: dict, ticks: dict[str, int]) -> list[dict]:
    """Build Chinese referee markers strictly for stages that actually triggered."""
    cfg, stages = summary["config"], summary["stages"]
    d_seat, a_seat = cfg["defender"], cfg["attacker"]
    lure, ch, blk, rel, bmb = (
        summary["lure"], summary["channel"], summary["blockade"], summary["release"], summary["bombard"],
    )
    items: list[tuple[int, str, str]] = []
    if stages["shore_lure"]["triggered"] and "fort_fire" in ticks:
        items.append((
            ticks["fort_fire"],
            "岸堡诱船开火",
            f"席位 {d_seat} 的岸堡首次开火。全局射程内战损 {lure['losses_in_fort_range']} 艘，岸堡伤害 {lure['fort_damage']:g}。",
        ))
    if stages["channel_contest"]["triggered"] and "channel" in ticks:
        items.append((
            ticks["channel"],
            "舰队抢占航道",
            f"席位 {d_seat} 至少两舰抵达航道。全局独控 {ch['channel_defender_held_s']:g} 秒，争夺 {ch['channel_contested_s']:g} 秒。",
        ))
    if stages["port_blockade"]["triggered"] and "seal" in ticks:
        items.append((
            ticks["seal"],
            "泊位占满封港",
            f"席位 {d_seat} 占满主坞 {blk['berth_count']} 处泊位。全局封锁 {blk['blockade_sealed_s']:g} 秒，堵住 {blk['sealed_unlaunched_ships']} 艘完工船。",
        ))
        if "stall" in ticks:
            items.append((
                ticks["stall"],
                "完工排队阻塞",
                f"主坞完工船等待出港。敌军封锁耽搁 {blk['sealed_stalled_s']:g} 秒，其他原因耽搁 {blk['other_stalled_s']:g} 秒。",
            ))
    if stages["release_or_switch"]["triggered"]:
        if rel["port_switch_triggered"] and "alt_built" in ticks:
            items.append((
                ticks["alt_built"],
                "换口建备用坞",
                f"席位 {a_seat} 在备用湾建成新坞。备用港后续出港 {rel['launched_alt_ships']} 艘。",
            ))
        if rel["port_switch_triggered"] and "alt_launch" in ticks:
            items.append((
                ticks["alt_launch"],
                "备用港首舰出港",
                f"备用坞首舰下水。解封或换口后出港 {rel['post_release_launched']} 艘，驶离港区 {rel['post_release_exited']} 艘。",
            ))
        if rel["unblock_triggered"]:
            unblock_tick = ticks.get("sealed_release")
            if unblock_tick is not None:
                items.append((
                    unblock_tick,
                    "主港解封放行",
                    f"主坞解封后放行 {rel['sealed_stalled_released']} 艘被堵的船。后续出港 {rel['post_release_launched']} 艘，驶离港区 {rel['post_release_exited']} 艘。",
                ))
    if stages["shore_bombard"]["triggered"] and "bombard_hit" in ticks:
        items.append((
            ticks["bombard_hit"],
            "炮舰岸轰命中",
            f"炮舰首次命中岸上目标。全局对岸建筑伤害 {bmb['damage_structures']:g}，摧毁 {bmb['structures_destroyed']} 座。",
        ))
    return _merge_markers(items)


def _record_event_ticks(ticks: dict[str, int], referee: ChainReferee, world, new_events: list[dict]) -> bool:
    """Track first-occurrence candidate ticks; return True if world.tick was newly tagged."""
    types, now, hit = world.rules.types, world.tick, False

    def mark(key: str, tick_val: int | None) -> None:
        nonlocal hit
        if key not in ticks and tick_val is not None:
            ticks[key] = int(tick_val)
            hit = hit or ticks[key] == now

    for ev in new_events:
        kind = ev["event"]
        if kind == "fire" and referee.fort_id is not None and ev["actor"] == referee.fort_id:
            mark("fort_fire", ev["tick"])
        elif kind == "damage" and "bombard_hit" not in ticks:
            src, tgt = referee.actors.get(ev["actor"]), referee.actors.get(ev["target"])
            if src and src["kind"] == "cannon_galleon" and tgt and types[tgt["kind"]].medium == "land":
                mark("bombard_hit", ev["tick"])

    if referee.defender_channel_arrival_s is not None:
        mark("channel", now)
    mark("seal", referee.first_seal_tick)
    mark("stall", referee.first_stall_tick)
    if referee.alt_dock_built_s is not None:
        mark("alt_built", now)
    mark("alt_launch", referee.first_alt_launch_tick)
    mark("sealed_release", referee.first_sealed_release_tick)
    return hit


def capture_chain(
    cfg: ChainConfig,
    *,
    rules: Rules | None = None,
    every: int = 1,
    seat: int | None = None,
    stats: bool = False,
) -> tuple[dict, dict]:
    """Run one coastal chain with real cadence and build a sim.viewer.v1 record and summary."""
    if type(every) is not int or every < 1:
        raise ValueError("sampling stride must be a positive integer")
    world, coast = setup_world(cfg, rules=rules)
    if seat is not None and (type(seat) is not int or seat not in world.players):
        raise ValueError("unknown observer seat")

    initial_checksum = world.checksum()
    policies = build_policies(cfg, coast, world.rules)
    referee = ChainReferee(cfg, coast, world)
    step_interval = max(1, round(cfg.interval_s * world.hz))
    regular_stride = step_interval * every

    regular: dict[int, dict] = {0: viewer.frame(world, seat)}
    regular_bytes = _frame_bytes(regular[0])
    extra: dict[int, dict] = {}
    ticks: dict[str, int] = {}

    while world.outcome is None and world.tick < world.limit:
        if world.tick % step_interval == 0:
            batch = {}
            for slot in sorted(policies):
                if not world.players[slot].defeated:
                    orders = tuple(policies[slot](world.observe(slot)))
                    if orders:
                        batch[slot] = orders
            if batch:
                referee.record_commands(batch)
                world.issue(batch)

        event_start = len(world.events)
        world.step()
        referee.sample_tick(world)
        newly_tagged = _record_event_ticks(ticks, referee, world, world.events[event_start:])

        is_final = world.outcome is not None or world.tick >= world.limit
        if is_final or world.tick % regular_stride == 0:
            shot = viewer.frame(world, seat)
            regular_bytes += _frame_bytes(shot)
            if regular_bytes > viewer.MAX_BYTES:
                raise ValueError("diagnostic recording exceeds 64 MiB, increase --every or reduce --limit-s")
            regular[world.tick] = shot
        elif seat is None and newly_tagged:
            extra[world.tick] = {"tick": world.tick, "views": {"ref": viewer.frame(world)["views"]["ref"]}}

    summary = referee.summarize(world, initial_checksum=initial_checksum)
    markers = build_markers(summary, ticks) if seat is None else []

    assembled, total_bytes = dict(regular), regular_bytes
    for entry in markers:
        mtick = entry["tick"]
        if mtick not in assembled:
            if mtick not in extra:
                raise RuntimeError(f"missing captured referee frame for marker tick {mtick}")
            total_bytes += _frame_bytes(extra[mtick])
            if total_bytes > viewer.MAX_BYTES:
                raise ValueError("diagnostic recording exceeds 64 MiB, increase --every or reduce --limit-s")
            assembled[mtick] = extra[mtick]

    record = {
        "schema": "sim.viewer.v1",
        "mode": "scenario",
        "hz": world.hz,
        "interval": cfg.interval_s,
        "every": every,
        "terrain": list(world.grid.rows),
        "rules": world.rules.fingerprint,
        "harvest": viewer.harvest_fingerprint(getattr(world, "harvest", None)),
        "frames": [assembled[t] for t in sorted(assembled)],
        "stop": (world.outcome or {}).get("status", "sample") if seat is None else "sample",
    }
    if seat is None and world.outcome and world.outcome.get("winners"):
        record["winners"] = [str(k) for k in world.outcome["winners"]]
    if any(any(row) for row in world.grid.heights):
        record["heights"] = [list(row) for row in world.grid.heights]
    if stats:
        record["startPage"] = "stats"
    if markers:
        record = viewer.marked(record, markers)
    return record, summary


def export_chain(
    cfg: ChainConfig,
    output: Path | str,
    *,
    rules: Rules | None = None,
    every: int = 1,
    seat: int | None = None,
    stats: bool = False,
) -> tuple[Path, dict, dict]:
    """Capture and exclusively save a standalone offline viewer HTML page."""
    dest = Path(output)
    if dest.suffix.lower() != ".html":
        raise ValueError("choose a new .html output path")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("output already exists, choose another name")
    record, summary = capture_chain(cfg, rules=rules, every=every, seat=seat, stats=stats)
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_new_file(dest, viewer.render(record))
    return dest, record, summary


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--variant", choices=VARIANTS, default="baseline")
    cli.add_argument("--seed", type=int, default=41)
    cli.add_argument("--reverse", action="store_true", help="mirror map and starting sides")
    cli.add_argument("--hz", type=int, default=DEFAULT_HZ)
    cli.add_argument("--limit-s", type=float, default=DEFAULT_LIMIT_S)
    cli.add_argument("--interval-s", type=float, default=DEFAULT_INTERVAL_S)
    cli.add_argument("--defender", type=int, default=7)
    cli.add_argument("--attacker", type=int, default=2)
    cli.add_argument("--every", type=int, default=1, help="record every N controller observations")
    cli.add_argument("--seat", type=int, default=None, help="export ONLY this seat without referee data")
    cli.add_argument("--stats", action="store_true", help="open at the final sample in statistics view")
    cli.add_argument("--rules", type=Path, default=None, help="optional sim.rules.v1 JSON path")
    cli.add_argument("--output", type=Path, required=True, help="new .html output path (never overwrites)")
    args = cli.parse_args(argv)
    try:
        cfg = ChainConfig(
            variant=args.variant, seed=args.seed, reverse=args.reverse, hz=args.hz,
            limit_s=args.limit_s, interval_s=args.interval_s, defender=args.defender, attacker=args.attacker,
        )
        rules = Rules.load(args.rules) if args.rules is not None else Rules.load()
        saved, record, summary = export_chain(
            cfg, args.output, rules=rules, every=args.every, seat=args.seat, stats=args.stats,
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        cli.error(str(exc))

    raw = saved.read_bytes()
    meta = {
        "output": saved.name, "variant": cfg.variant, "seed": cfg.seed, "reverse": cfg.reverse,
        "seat": args.seat, "frames": len(record["frames"]), "markers": len(record.get("markers", [])),
        "end_tick": record["frames"][-1]["tick"], "initial_checksum": summary["initial_checksum"],
        "final_checksum": summary["final_checksum"], "trace_sha256": summary["trace_sha256"],
        "triggered_count": summary["triggered_count"], "stages": summary["stages"],
        "accounting_ok": summary["economy"]["accounting_ok"],
        "rejected_orders": summary["economy"]["rejected_orders"],
        "bytes": len(raw), "sha256": sha256(raw).hexdigest(),
    }
    print(json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if meta["accounting_ok"] and meta["rejected_orders"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

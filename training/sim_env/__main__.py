"""Collect, verify or export an offline teacher demonstration. No training is started."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .actions import require
from .environment import Environment, NATIVE, PASSIVE, _game
from .archive import export_seat, replay, save_private


def collect(path, directory, *, rules=None, book=None):
    plan = json.loads(Path(path).read_text(encoding="utf8"))
    required = {"schema", "mode", "game", "agents"}
    require(
        plan.get("schema") == "sim.env.demo.v1"
        and required <= set(plan)
        and set(plan) <= required | {"seed", "reverse", "interval", "max_steps"},
        "invalid demo plan",
    )
    game = _game(plan)
    manual = plan["mode"] == "scenario"
    if manual:
        opponents = {s["id"]: PASSIVE for s in game["slots"] if s["id"] not in plan["agents"]}
    else:
        opponents = {}
    teachers = {} if manual else {k: NATIVE for k in plan["agents"]}
    env = Environment(
        game,
        agents=plan["agents"],
        teachers=teachers,
        opponents=opponents,
        rules=rules,
        book=book,
        seed=plan.get("seed"),
        reverse=plan.get("reverse", False),
        interval=plan.get("interval"),
        max_steps=plan.get("max_steps"),
    )
    while not env.done:
        env.step({k: () if manual else env.teacher(k) for k in env.active})
    save_private(env, directory)
    result = replay(directory)
    require(all(result.trajectory(k) == env.trajectory(k) for k in env.agents), "trajectory mismatch")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    run = tasks.add_parser("collect", help="follow built-in policies or keep initial scenario orders")
    run.add_argument("plan", type=Path)
    run.add_argument("directory", type=Path, nargs="?", help="default: fresh project simulation folder")
    run.add_argument("--rules", type=Path)
    run.add_argument("--book", type=Path, help="custom openings for a match")
    tasks.add_parser("verify").add_argument("directory", type=Path)
    write = tasks.add_parser("export", help="write a new single-seat JSONL dataset")
    write.add_argument("directory", type=Path)
    write.add_argument("seat", type=int)
    write.add_argument("output", type=Path, nargs="?", help="default: fresh per-seat training dataset")
    args = parser.parse_args(argv)
    generated = None
    try:
        if args.task == "collect" and args.directory is None:
            from tools.project_data import next_folder
            generated = args.directory = next_folder("simulations", "episode")
        if args.task == "export" and args.output is None:
            from tools.project_data import next_folder
            folder = next_folder("training", "demonstration")
            generated = args.output = folder / f"seat-{args.seat}.jsonl"
        if args.task == "collect":
            episode = collect(args.plan, args.directory, rules=args.rules, book=args.book)
        else:
            episode = replay(args.directory)
        summary = dict(steps=episode.steps, terminated=episode.terminated, truncated=episode.truncated)
        if args.task == "export":
            summary["seat_sha256"] = export_seat(episode, args.seat, args.output)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if generated is not None:
        summary["output"] = str(generated)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()

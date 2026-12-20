"""Training boundary and replay tests. None use a live game or a notebook runtime."""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from sim import Order, Rules
from sim.arena import Arena, Army
from sim.match import Match, openings, setup
from sim.run import run
from training.sim_env import Environment, NATIVE, PASSIVE, export_seat, replay, save_private
from training.sim_env.__main__ import collect, main

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "training" / "sim_env"


def scene(hidden=False):
    units = [
        dict(label="rider", owner=2, kind="knight", pos=[5.5, 10.5]),
        dict(label="helper", owner=2, kind="villager", pos=[5.5, 13.5]),
        dict(label="friend", owner=7, kind="scout", pos=[7.5, 11.5]),
        dict(label="enemy", owner=9, kind="skirmisher", pos=[10.5, 10.5]),
    ]
    nodes = [dict(label="forest", kind="wood", pos=[6.5, 13.5], amount=500)]
    if hidden:
        units.insert(0, dict(label="secret", owner=9, kind="castle", pos=[54, 20]))
        nodes.insert(0, dict(label="ore", kind="gold", pos=[44, 18], amount=778891))
    return dict(
        schema="sim.scenario.v1",
        map=dict(width=64, height=32),
        units=units,
        nodes=nodes,
        slots=[dict(id=2, team=4), dict(id=7, team=4), dict(id=9, team=5)],
        hz=4,
        seed=883139 if hidden else 1,
        limit_s=8,
    )


def custom(hidden=False, **kwargs):
    return Environment(scene(hidden), agents=(2,), opponents={7: PASSIVE, 9: PASSIVE}, **kwargs)


class Counter:
    def __init__(self):
        self.calls = 0

    def __call__(self, view):
        self.calls += 1
        actor = view.own[0]
        return [Order(actor.id, "move", point=(actor.pos[0], actor.pos[1] + (-1) ** self.calls))]


class EnvironmentTests(unittest.TestCase):
    def test_hidden_army_node_order_seed_and_receipts_cannot_change_a_seat_dataset(self):
        a, b = custom(), custom(True)
        self.assertEqual(a.observe(2), b.observe(2))
        self.assertEqual(a.observe(2).allies, (2, 7))
        for k in (7, 9, True, 1):
            with self.assertRaises(ValueError):
                a.observe(k)
        own = a.observe(2).own
        orders = [*a.space(2).attacks(own[0].id), Order(own[1].id, "gather", -1)]
        self.assertEqual(len(orders), 2)
        for env in (a, b):
            env.step({2: orders})
            env.step({2: []})
            worker = env.observe(2).own[1]
            self.assertEqual(worker.order.target, -1)
            self.assertEqual(env.observe(2).resources[0][1], "wood")
        self.assertEqual(a.trajectory(2), b.trajectory(2))
        with TemporaryDirectory() as folder:
            left, right = (Path(folder) / k for k in ("left", "right"))
            self.assertEqual(export_seat(a, 2, left), export_seat(b, 2, right))
            self.assertEqual(left.read_bytes(), right.read_bytes())
            self.assertNotIn(b"778891", right.read_bytes())
            for key in ("world", "winners", "receipts", "seed", "opponents", "events", "outcome"):
                self.assertNotIn(f'"{key}"'.encode(), right.read_bytes())
            self.assertEqual({t.reward for t in b.trajectory(2)}, {None})

    def test_raw_enemy_id_allies_unknown_nodes_and_duplicate_actors_cannot_advance_time(self):
        env = custom(True)
        before = env.observe(2)
        rider, worker = before.own
        ally = next(c.id for c in before.visible if c.owner == 7)
        invalid = [
            {},
            {2: [], 9: []},
            {True: []},
            {2: [Order(rider.id, "attack", ally)]},
            {2: [Order(rider.id, "attack", (9 << 32) + 2)]},
            {2: [Order((9 << 32) + 2, "guard")]},
            {2: [Order(worker.id, "gather", -2)]},
            {2: [Order(rider.id, "move", point=(float("nan"), 2))]},
            {2: [Order(rider.id, "guard", item="unexpected")]},
            {2: [Order(rider.id, "move", point=(50, 5)), Order(rider.id, "idle")]},
        ]
        for attempt in invalid:
            with self.subTest(attempt=attempt), self.assertRaises(ValueError):
                env.step(attempt)
            self.assertEqual(env.observe(2), before)
            self.assertFalse(env.steps)
        data = [8, 9]
        result = env.step({2: [Order(rider.id, "move", point=data)]})
        data[0] = 40
        self.assertEqual(result[2].actions[0].point, (8, 9))

    def test_paid_intents_use_one_observed_budget_and_no_shared_locations(self):
        game = scene()
        game["slots"][0].update(stock=[50, 25, 0, 0])
        game["units"].extend(
            [
                dict(label="home", owner=2, kind="town_center", pos=[3, 7]),
                dict(label="second", owner=2, kind="villager", pos=[7, 14]),
            ]
        )
        env = Environment(game)
        rider, first, home, second = env.observe(2).own
        space = env.space(2)
        build = Order(first.id, "build", point=(4, 16), item="house")
        train = Order(home.id, "train", item="villager")
        self.assertEqual(space.check([build, train]), (build, train))
        for actions in (
            [build, Order(second.id, "build", point=(8, 16), item="house")],
            [build, Order(second.id, "build", point=(4, 16), item="house")],
            [Order(first.id, "build", point=(6, 14), item="house")],
            [Order(first.id, "build", point=(19, 14), item="house")],
            [Order(home.id, "research", item="feudal")],
            [Order(home.id, "train", item="knight")],
        ):
            with self.assertRaises(ValueError):
                space.check(actions)
        env.step({2: [build, train], 7: [], 9: []})
        self.assertEqual(env.observe(2).stock, (0, 0, 0, 0))

    def test_field_ids_round_trip_and_odd_seat_ids_are_supported(self):
        cfg = Rules.load().export()
        cfg["types"]["farm"].update(requires=(), cost=(0, 17, 0, 0), seconds=2)
        cfg["supplies"] = {"farm": ["food", 1]}
        game = dict(
            schema="sim.scenario.v1",
            map=dict(width=30, height=22),
            hz=4,
            slots=[dict(id=109, stock=(0, 17, 0, 0))],
            units=[
                dict(label="home", owner=109, kind="town_center", pos=[4, 11]),
                dict(label="field", owner=109, kind="farm", pos=[8, 11]),
                dict(label="worker", owner=109, kind="villager", pos=[8, 11]),
                dict(label="other", owner=109, kind="villager", pos=[9, 11]),
            ],
        )
        env = Environment(game, rules=Rules.from_dict(cfg))
        _, field, worker, other = env.observe(109).own
        self.assertEqual(field.resource_id, -1)
        gather = Order(worker.id, "gather", field.resource_id)
        renew = Order(worker.id, "renew", field.id)
        with self.assertRaises(ValueError):
            env.step({109: [renew]})
        with self.assertRaises(ValueError):
            env.step({109: [gather, Order(other.id, "gather", field.resource_id)]})
        env.step({109: [gather]})
        for _ in range(10):
            env.step({109: []})
        self.assertEqual(env.observe(109).stock[0], 1)
        env.step({109: [renew]})
        env.step({109: []})
        self.assertEqual(env.observe(109).stock, (1, 0, 0, 0))
        self.assertEqual(env.observe(109).own[2].order, gather)

    def test_same_callback_template_isolated_across_roles_resets_and_snapshots(self):
        policy = Counter()
        env = Environment(scene(), agents=(2,), opponents={7: PASSIVE, 9: policy}, teachers={2: policy})
        first = env.teacher(2)
        self.assertEqual(env.teacher(2), first)
        snap = env.snapshot()
        branch = env.fork(snap)
        with self.assertRaises(ValueError):
            env.step({2: [Order(0, "idle")]})
        self.assertEqual(env.step({2: first}), branch.step({2: first}))
        second = env.teacher(2)
        self.assertNotEqual(second, first)
        self.assertEqual(second, branch.teacher(2))
        branch.step({2: second})
        self.assertEqual(env.steps, 1)
        self.assertEqual(snap.fork().steps, 0)
        self.assertEqual(env.reset()[2], snap.fork().observe(2))
        self.assertEqual(env.teacher(2), first)
        self.assertEqual(policy.calls, 0)

    def test_fork_with_a_projectile_in_flight_is_independent(self):
        game = Arena(
            Army("galley"),
            Army("transport"),
            terrain="water",
            distance=5.5,
            hz=4,
            interval=0.25,
            limit_s=5,
        )
        cfg = Rules.load().export()
        cfg["types"]["galley"].update(accuracy=1)
        env = Environment(game, rules=Rules.from_dict(cfg))
        env.step({1: env.space(1).attacks(env.observe(1).own[0].id), 2: []})
        snap = env.snapshot()
        victim = env.observe(2).own[0]
        retreat = snap.fork()
        move = Order(victim.id, "move", point=(victim.pos[0] + 4, victim.pos[1]))
        for i in range(3):
            retreat.step({1: [], 2: [move] if not i else []})
            env.step({1: [], 2: []})
        self.assertLess(env.observe(2).own[0].hp, victim.hp)
        self.assertEqual(retreat.observe(2).own[0].hp, victim.hp)
        self.assertEqual(snap.fork().observe(2).own[0], victim)

    def test_terminal_volley_takes_priority_over_horizon_and_does_not_set_a_reward(self):
        game = dict(
            schema="sim.scenario.v1",
            map=dict(width=20, height=12),
            hz=4,
            limit_s=0.25,
            victory="last_standing",
            slots=[dict(id=3), dict(id=42)],
            units=[
                dict(label="a", owner=3, kind="villager", hp=1, pos=[5, 5]),
                dict(label="b", owner=42, kind="villager", hp=1, pos=[5.6, 5]),
            ],
        )
        env = Environment(game, max_steps=1)
        actions = {k: env.space(k).attacks(env.observe(k).own[0].id) for k in env.agents}
        step = env.step(actions)
        self.assertEqual(env.active, ())
        self.assertTrue(env.done and env.terminated and not env.truncated)
        for t in step.values():
            self.assertTrue(t.terminated and not t.truncated)
            self.assertEqual(t.next_view.own, ())
            self.assertIsNone(t.reward)
        with self.assertRaises(ValueError):
            env.step({})
        env.reset()
        result = env.step({3: [], 42: []})
        self.assertTrue(env.truncated and not env.terminated)
        self.assertEqual(result[3].next_view.tick, 1)

    def test_defeated_teammate_is_inactive_before_team_result(self):
        game = scene()
        game["victory"] = "last_standing"
        game["units"] = [u for u in game["units"] if u["owner"] != 2]
        env = Environment(game, agents=(2,), opponents={7: PASSIVE, 9: PASSIVE}, max_steps=2)
        gone = env.step({2: []})[2]
        self.assertTrue(gone.inactive and not gone.terminated and not env.done)
        self.assertEqual(env.active, ())
        with self.assertRaises(ValueError):
            env.step({2: []})
        self.assertTrue(env.step({})[2].truncated)

    def test_configurable_ffa_team_and_self_play_with_native_teacher(self):
        for teams in ((1, 1, 2), (4, 5, 5, None), (None,) * 5):
            game = Match(teams=teams, terrain="coast", limit_s=40)
            book = openings()
            env = Environment(
                game,
                agents=(1, 2),
                teachers={1: NATIVE, 2: NATIVE},
                seed=231,
                reverse=True,
                max_steps=3,
                book=book,
            )
            book["labor"].clear()
            saved = env.reset()
            self.assertEqual(set(saved), {1, 2})
            branch = env.fork()
            while not env.done:
                acts = {k: env.teacher(k) for k in env.active}
                self.assertEqual(env.step(acts), branch.step(acts))
            self.assertTrue(env.truncated and not env.terminated)
            self.assertEqual(env.steps, 3)
            self.assertEqual(env.reset(seed=231), saved)

    def test_native_and_adapter_paths_produce_the_same_referee_state(self):
        cfg = Match(
            teams=(1, 1, 2), strategies=("balanced", "boom", "rush"), terrain="coast", limit_s=125
        )
        env = Environment(cfg, agents=(1, 2), teachers={1: NATIVE, 2: NATIVE}, seed=843015)
        while not env.done:
            env.step({k: env.teacher(k) for k in env.active})
        world, policies = setup(cfg, seed=843015)
        run(world, policies, interval=cfg.interval)
        self.assertEqual(world.checksum(), env._world.checksum())

    def test_reject_invalid_roles_timing_and_unsafe_shared_closures(self):
        data = []

        def shared(view):
            data.append(view.tick)
            return []

        for args in (
            dict(agents=()),
            dict(agents=[2, 2]),
            dict(agents=[1]),
            dict(agents=[True]),
            dict(agents=[2], opponents={2: PASSIVE}),
            dict(agents=[2]),
            dict(max_steps=False),
            dict(teachers={2: shared}),
            dict(teachers={2: NATIVE}),
            dict(teachers={4: Counter()}),
            dict(interval=0.36),
            dict(reverse=True),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Environment(scene(), **args)



def missing_from_allow_list(root, listed):
    """Sim modules imported (at any depth, lazily included) or JSON read via with_name() by
    the listed sim sources that are not themselves on the allow-list."""
    missing = set()
    for name in sorted(n for n in listed if n.startswith("sim/") and n.endswith(".py")):
        tree = ast.parse((root / name).read_text(encoding="utf8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                targets = [node.module] if node.module else [a.name for a in node.names]
                for target in targets:
                    first = target.split(".")[0]
                    if (root / "sim" / (first + ".py")).is_file() and f"sim/{first}.py" not in listed:
                        missing.add(f"sim/{first}.py")
                    elif (root / "sim" / first).is_dir() and f"sim/{first}/__init__.py" not in listed:
                        missing.add(f"sim/{first}/")
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr == "with_name" and node.args
                  and isinstance(node.args[0], ast.Constant) and str(node.args[0].value).endswith(".json")
                  and f"sim/{node.args[0].value}" not in listed):
                missing.add(f"sim/{node.args[0].value}")
    return sorted(missing)


class ArchiveTests(unittest.TestCase):
    def test_source_allow_list_is_closed_under_imports_and_default_json(self):
        from training.sim_env import archive

        listed = {"sim/" + n for n in archive._SIM} | {"training/sim_env/" + n for n in archive._ENV}
        self.assertEqual(missing_from_allow_list(ROOT, listed), [])
        self.assertTrue({"sim/systems.py", "sim/relations.py", "sim/civilizations.py"} <= listed)
        self.assertNotIn("sim/standard.json", listed)   # not read by this runtime

    def test_freshly_exported_source_runs_without_workspace_or_site_packages(self):
        env = custom()
        env.step({2: []})
        with TemporaryDirectory() as folder:
            root = Path(folder) / "study"
            save_private(env, root)
            process = subprocess.run(
                [sys.executable, "-B", "-S", "-m", "training.sim_env", "verify", ".."],
                cwd=root / "source",
                env={**os.environ, "PYTHONPATH": ""},
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            self.assertEqual(json.loads(process.stdout)["steps"], 1)

    def test_native_teacher_and_custom_data_replay_without_importing_saved_code(self):
        env = Environment(
            Arena(Army("knight"), Army("militia"), distance=3, limit_s=14),
            teachers={1: NATIVE},
            opponents={2: Counter()},
            max_steps=3,
        )
        while not env.done:
            env.step({k: env.teacher(k) for k in env.active})
        with TemporaryDirectory() as temp:
            root = Path(temp) / "private"
            manifest = save_private(env, root)
            self.assertFalse(manifest["calibrated"])
            self.assertEqual(manifest["native_trials"], 0)
            with self.assertRaises(FileExistsError):
                save_private(env, root)
            restored = replay(root)
            self.assertEqual(restored.trajectory(1), env.trajectory(1))
            path = Path(temp) / "public.jsonl"
            self.assertEqual(export_seat(restored, 1, path), manifest["seat_sha256"]["1"])
            with self.assertRaises(FileExistsError):
                export_seat(env, 1, path)
            with self.assertRaises(ValueError):
                export_seat(restored, 2, Path(temp) / "opponent.jsonl")
            for name in ("source/sim/world.py", "setup.json", "decisions.jsonl", "manifest.json"):
                p = root / name
                saved = p.read_bytes()
                p.write_bytes(saved + b" ")
                with self.subTest(name=name), self.assertRaises(ValueError):
                    replay(root)
                p.write_bytes(saved)

    def test_partial_recording_custom_teacher_and_data_only_replay(self):
        env = custom(teachers={2: Counter()})
        env.step({2: []})
        with TemporaryDirectory() as temp:
            root = Path(temp) / "study"
            save_private(env, root)
            result = replay(root)
            self.assertFalse(result.terminated or result.truncated)
            self.assertEqual(result.trajectory(2), env.trajectory(2))
            path = root / "decisions.jsonl"
            changed = json.loads(path.read_bytes())
            changed["teachers"][0][1][0]["point"] = [8, 8]
            raw = (json.dumps(changed, separators=(",", ":")) + "\n").encode()
            path.write_bytes(raw)
            header = root / "manifest.json"
            manifest = json.loads(header.read_bytes())
            manifest["files"]["decisions.jsonl"] = hashlib.sha256(raw).hexdigest()
            header.write_text(
                json.dumps(manifest, separators=(",", ":")) + "\n", encoding="utf8", newline="\n"
            )
            with self.assertRaisesRegex(ValueError, "trajectory"):
                replay(root)

    def test_cli_builtin_examples_and_manual_scenario(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            temp = Path(folder)
            for source, status in (("arena", True), ("match", False)):
                episode = collect(MODULE / (source + ".json"), temp / source)
                self.assertEqual(episode.terminated, status)
                self.assertEqual(episode.truncated, not status)
                self.assertTrue(all(t.actions == t.teacher for t in episode.trajectory(1)))
            spec = temp / "manual.json"
            spec.write_text(
                json.dumps(
                    dict(
                        schema="sim.env.demo.v1", mode="scenario", game=scene(), agents=[2], max_steps=1
                    )
                ),
                encoding="utf8",
            )
            bundle, export = temp / "manual", temp / "seat.jsonl"
            main(["collect", str(spec), str(bundle)])
            main(["verify", str(bundle)])
            main(["export", str(bundle), "2", str(export)])
            self.assertEqual(json.loads(export.read_bytes())["view"]["owner"], 2)

    def test_notebook_has_no_saved_outputs_and_only_local_cells(self):
        doc = json.loads((MODULE / "collect.ipynb").read_bytes())
        self.assertEqual(doc["nbformat"], 4)
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                tree = ast.parse("".join(cell["source"]))
                self.assertFalse(
                    any(
                        isinstance(node, ast.ImportFrom)
                        and node.module.startswith(("google", "requests"))
                        for node in ast.walk(tree)
                    )
                )

"""Export two archived SEA-06 trials with exact event navigation. No game or network.

Run in a fresh process from the project root, using the verified local experiment:
  py -3.11 -m tools.sim_campaign_view pursue build/viewer/strait-pursuit.html
  py -3.11 -m tools.sim_campaign_view reserve build/viewer/strait-reserve.html
  py -3.11 -m tools.sim_campaign_view reserve build/viewer/defender.html --seat 2
  py -3.11 -m tools.sim_campaign_view pursue build/viewer/strait-pursuit.html --check

Only the local campaign-v1/runner snapshot and imperial-panel traces matching
44c85e26d13f604eeb670d811d84f36cfb3b2b9d are supported. The viewer is current.
"""
import argparse
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "build/study-inputs/campaign-v1"
PANEL = ROOT / "experiments/campaign/imperial-v1.json"
RULES = WORK.parent / "landing-v1/imperial.rules.json"
PANEL_SHA = "1583b4e2ebb8a1315df8624ea968e12377475dfe4a3273f10bb8958ad8ff8add"
RULES_SHA = "0a2ef2a714c3d13cf59b8fdf286fb505a986f8b63f38140673e5677b53ef6148"
# sim/__init__.py imports this module even when no scripted scenario is loaded.
SCENARIO_SHA = "6b5226d261a208b60849d75ea73f42ca06df90d8c71db05863c69f10a53a8886"
CASES = ("pursue", "reserve")
SEED = 600141


def _verify(data, expected):
    if sha256(data).hexdigest() != expected:
        raise ValueError("archived content changed")
    return data


def _text(path, expected):
    return _verify(path.read_text(encoding="utf8").encode(), expected)


def panel():
    return json.loads(_text(PANEL, PANEL_SHA))


def _trial(folder, case, summary):
    if case not in CASES:
        raise ValueError("unknown campaign case")
    row, = (r for r in summary["rows"] if r["case"] == case and r["seed"] == SEED
            and not r["mirror"] and not r["swap"])
    with gzip.open(folder/f"{case}-{SEED}-s0-m0.json.gz", "rb") as stream:
        raw = json.loads(_verify(stream.read(4*1024*1024), row["trial_sha256"]))
    if (raw["schema"] != "coast.trial.v1" or raw["outcome"]["fingerprint"] != summary["rules"]
            or {**raw["params"], **raw["metrics"], "trial_sha256": row["trial_sha256"]} != row):
        raise ValueError("trial metadata differs from frozen panel")
    return raw


@contextmanager
def _frozen():
    """Import only digest-checked copies. Never put the build tree or its caches on sys.path."""
    if any(n == "sim" or n.startswith(("sim.", "tools.sim_campaign")) for n in sys.modules
           if n != "tools.sim_campaign_view"):
        raise ValueError("use a fresh Python process for the archived engine")
    import tools
    summary = panel()
    _text(WORK/"imperial-panel/summary.json", PANEL_SHA)
    hashes = dict(summary["source"], **{"sim/scenario.py": SCENARIO_SHA})
    # Both file names and digests are covered by the pinned panel or the additional pin above.
    content = {k: _text(WORK/"runner"/k, h) for k, h in hashes.items()}
    cfg = _verify(RULES.read_bytes(), RULES_SHA)
    with TemporaryDirectory() as path:
        stage = Path(path)
        for name, data in content.items():
            dest = stage/name
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(data)
        (stage/"rules.json").write_bytes(cfg)
        original, bytecode = tools.__path__, sys.dont_write_bytecode
        sys.path.insert(0, path)
        tools.__path__ = [str(stage/"tools")]
        sys.dont_write_bytecode = True
        try:
            import sim
            if Path(sim.__file__).resolve() != (stage/"sim/__init__.py").resolve():
                raise ValueError("unexpected simulation import")
            sim.__path__.append(str(ROOT/"sim"))
            rules = sim.Rules.load(stage/"rules.json")
            if rules.fingerprint != summary["rules"]:
                raise ValueError("unexpected rule fingerprint")
            yield rules, summary
        finally:
            sys.path.remove(path)
            tools.__path__ = original
            sys.dont_write_bytecode = bytecode


def markers(case, raw):
    """Derive timestamps from measured outcomes, never from travel-time predictions."""
    m = raw["metrics"]
    hz = raw["params"]["hz"]
    events = raw["events"]
    a = raw["params"]["attack_slot"]
    kind = {e["actor"]: e["kind_name"] for e in events if e["event"] == "spawn"}
    losses = [e for e in events if e["event"] == "death" and e["owner"] != a]
    sunk = [e for e in losses if e["kind_name"] == "galley" and kind.get(e["source"]) == "castle"]
    pikes = [e for e in losses if e["kind_name"] == "pikeman"
             and kind.get(e["source"]) in ("galley", "fire_ship", "cannon_galleon")]
    blocked, = (x for x in m["exits"] if x["intercepted"])
    guard = raw["config"]["guard"]
    items = []

    def add(seconds, label, note):
        tick = seconds*hz
        if int(tick) != tick:
            raise ValueError("event outside the simulation clock")
        items.append(dict(tick=int(tick), label=label, note=note))

    if case == "pursue":
        add(0, "追向滩头", "席位 1 从西岸进攻。席位 2 的长枪兵接到登陆警报后向东岸滩头追击。")
    elif case == "reserve":
        add(0, "内线防守", "席位 1 从西岸进攻。席位 2 的长枪兵留在内陆，等待来敌靠近。")
    else:
        raise ValueError("unknown case")
    add(m["castle_hit_s"], "岸堡首次命中", "西岸城堡首次打中追过来的战船。留意战船与城堡之间的距离。")
    add(sunk[-1]["tick"]/hz, "巡逻舰沉没", f"西岸城堡已击沉守方 {len(sunk)} 艘战船。")
    add(m["first_reinforcement_s"], "进攻方增援", "西岸船坞完成首艘增援战船。")
    add(blocked["born_s"]+blocked["died_after_s"], "出港遭截",
        f"守方新舰下水 {blocked['died_after_s']:g} 秒后，在原港区被击沉。")
    add(m["pressure"]["first_window"], "形成局部封锁",
        "回看此后 12 秒，原船坞周围 7.5 格内，进攻方至少有两艘战舰且数量占优。")
    add(m["bombard_s"], "炮舰开始压岸", "进攻方炮舰首次对守方船坞或军营造成伤害。")
    add(m["vanguard_s"], "斥候先行上岸", "运输船在东岸放下一名斥候。观察守方长枪兵接下来向哪里走。")
    add(m["port_down_s"], "守方船坞被毁", "东岸船坞消失。切到席位 2 可查看剩余部队和库存。")
    if case == "pursue":
        beach = next(f for f in raw["snapshots"]
                     if f["tick"] >= m["vanguard_s"]*hz and f["defend"]["beach"])
        add(beach["tick"]/hz, "长枪兵追到岸边", "登陆后首次观测到守方长枪兵进入离海岸 4.5 格以内的区域。")
        add(pikes[0]["tick"]/hz, "舰炮击杀追兵", "第一名长枪兵倒在海上火力下，进攻方主力尚未登陆。")
    add(m["main_s"], "骑士与冲车登陆",
        f"主力 {m['main_count']-1} 名骑士和 1 辆冲车已经上岸。此前海上火力已击杀 {m['sea_kills_before_main']} 名长枪兵。")
    if case == "pursue":
        add(pikes[-1]["tick"]/hz, "海上火力消耗守军", f"守方开局的 {guard} 名长枪兵中，已有 {len(pikes)} 名被舰船击杀。")
        strike = next(e for e in events if e["event"] == "damage" and e["damage"] > 0
                      and e["weapon"] == "ram" and kind[e["target"]] == "town_center")
        add(strike["tick"]/hz, "冲车抵达城镇中心", f"冲车首次打中守方城镇中心，实际扣除 {strike['damage']} 点生命。")
    else:
        alert = next(item for item in raw["logs"]["2"] if item["decision"] == "land_alarm")
        add(alert["tick"]/hz, "内线警报", "守方控制器记下登陆警报。长枪兵仍在内陆，骑士没有继续冲入基地。")
    add(m["barracks_down_s"], "军营被毁", "东岸军营消失。继续观察内陆的城镇中心和守军。")
    if case == "pursue":
        add(m["capital_down_s"], "城镇中心被毁", "冲车完成最后一击，进攻方获胜。")
    else:
        add(m["end_s"], "达到时限",
            f"城镇中心仍在，守方有 {m['exposed']} 名长枪兵进入滩头区。最后一次有效伤害在 {m['last_damage_s']:g} 秒。")
    return sorted(items, key=lambda item: item["tick"])


def _review(raw, rules, case, seat):
    from sim import Order, viewer
    from sim.economy import audit
    from sim.run import report
    from tools.sim_campaign import setup, protocol
    from tools.sim_campaign_referee import sample, summarize
    from tools.sim_campaign_report import canonical

    plan = protocol()
    world, _, attack, defend, chart, config = setup(case, seed=SEED, rules=rules, plan=plan)
    if world.checksum() != raw["initial"] or config != raw["config"]:
        raise ValueError("initial state differs from archived campaign")
    if seat is not None and (type(seat) is not int or seat not in world.players):
        raise ValueError("unknown observer")
    events = markers(case, raw) if seat is None else []
    keys = {e["tick"] for e in events}
    schedule = iter(raw["actions"])
    interval = world.ticks(config["interval"])
    history, frames = [], []
    size = 0
    while True:
        regular = world.tick % interval == 0 or world.outcome is not None
        if regular:
            # The judge sampled just before the order batch. Check the same instant.
            history.append(sample(world, attack, defend, chart, plan["referee"]))
            if world.outcome is None:
                orders = {}
                for slot in sorted(world.players):
                    if world.players[slot].defeated:
                        continue
                    tick, owner, commands = next(schedule, (None, None, None))
                    if (tick, owner) != (world.tick, slot):
                        raise ValueError("recorded decision clock mismatch")
                    orders[slot] = [Order(uid, verb, target, tuple(xy) if xy is not None else None, item)
                                    for uid, verb, target, xy, item in commands]
                if any(reason for _, _, reason in world.issue(orders)):
                    raise ValueError("unexpected rejected order")
        if regular or world.tick in keys:
            # Unloading occurs inside issue(). Show the new occupants at the actual tick.
            shot = viewer.frame(world, seat)
            if not regular:
                shot["views"] = {"ref": shot["views"]["ref"]}
            size += len(canonical(shot))
            if size > viewer.MAX_BYTES:
                raise ValueError("recording exceeds viewer limit")
            frames.append(shot)
        if world.outcome is not None:
            break
        world.step()
    audit(world)
    result = report(world)
    metrics = summarize(world, attack, defend, chart, history, plan["referee"], result)
    if next(schedule, None) is not None or world.checksum() != raw["final"]:
        raise ValueError("action stream or final state drift")
    for key, observed in (("snapshots", history), ("events", world.events),
                          ("outcome", result), ("metrics", metrics)):
        if canonical(observed) != canonical(raw[key]):
            raise ValueError("archived "+key+" changed")
    record = dict(schema="sim.viewer.v1", mode="scenario", hz=world.hz, interval=config["interval"],
                  every=1, terrain=list(world.grid.rows), rules=rules.fingerprint,
                  frames=frames, stop=result["status"] if seat is None else "sample")
    return viewer.marked(record, events) if events else record


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=CASES)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seat", type=int, choices=(1, 2))
    cli.add_argument("--check", action="store_true", help="verify an existing export without writing it")
    args = cli.parse_args(argv)
    output = args.output.resolve()
    if output.parent != ROOT/"build/viewer" or output.suffix.lower() != ".html":
        cli.error("choose an HTML file under build/viewer/")
    if output.exists() != args.check:
        cli.error("use --check for an existing file, otherwise choose a new name")
    with _frozen() as (rules, summary):
        from sim import viewer
        raw = _trial(WORK/"imperial-panel", args.case, summary)
        record = _review(raw, rules, args.case, args.seat)
        if args.check:
            if output.read_bytes() != viewer.render(record).encode("utf8"):
                raise ValueError("HTML differs from verified export")
        else:
            viewer.save(record, output)
    print(json.dumps(dict(verified=True, frames=len(record["frames"]), markers=len(record.get("markers", [])),
                          end_tick=record["frames"][-1]["tick"], seat=args.seat,
                          bytes=output.stat().st_size, sha256=sha256(output.read_bytes()).hexdigest())))


if __name__ == "__main__":
    main()

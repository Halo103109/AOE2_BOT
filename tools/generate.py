"""Produce local, single-player research AIs and read their tagged DE logs."""
import argparse
import json
from pathlib import Path
import re

from league import ARMIES, NAMES, ROOT, save

CLOCK, NEXT, OBS = 15841, 15842, 15843
FIELDS = ["start", "seconds", "target", "enemy_id"] + NAMES + ["end"]
IDS = {name: uid for name, _, _, uid in ARMIES}
DIFFICULTIES = {"hardest": "DIFFICULTY-HARDEST", "extreme": "DIFFICULTY-EXTREME"}


def rule(facts, actions):
    if len(facts) + len(actions) > 32:
        raise ValueError("Rule budget exceeded")
    body = facts + ["=>"] + actions
    return "(defrule\n" + "\n".join("    " + clause for clause in body) + "\n)\n"


def overlay(reply=None):
    """One unambiguous observed category per 15 game seconds, else abstain."""
    if reply is not None and (set(reply) != set(NAMES) or not set(reply.values()) <= set(NAMES)):
        raise ValueError("Unrecognised policy schema")
    rules = [rule(["(true)"], [f"(up-get-fact game-time 0 {CLOCK})"])]
    ready = ["(current-age == castle-age)", "(stance-toward target-player enemy)",
             f"(up-compare-goal {CLOCK} g:>= {NEXT})"]
    rules.append(rule(ready, [f"(set-goal {OBS} 0)"]))
    for uid in IDS.values():
        facts = [f"(players-unit-type-count target-player {other} "
                 + (">=" if uid == other else "<") + " 4)" for other in IDS.values()]
        rules.append(rule(ready + facts, [f"(set-goal {OBS} {uid})"]))
    if reply is None:
        values = ["c: my-player-number", f"g: {CLOCK}", "s: sn-target-player-number",
                  f"g: {OBS}"] + [f"g: {a[2]}" for a in ARMIES] + ["c: my-player-number"]
        rules.append(rule(ready, [
            f'(up-log-data 0 "ABT1 {field}=%d" {value})'
            for field, value in zip(FIELDS, values)]))
    else:
        for seen, choice in reply.items():
            unit = IDS[choice]
            rules.append(rule(ready + [f"(goal {OBS} {IDS[seen]})", f"(can-train {unit})"],
                              [f"(train {unit})"]))
    rules.append(rule(ready, [f"(up-modify-goal {NEXT} g:= {CLOCK})",
                              f"(up-modify-goal {NEXT} c:+ 15)"]))
    return "\n".join(rules)


def wrapper(game, extra, difficulty="hardest"):
    if difficulty not in DIFFICULTIES:
        raise ValueError("Choose hardest or extreme")
    common = game / "resources/_common"
    entry = (common / "drs/gamedata_x2/PromiDE.per2").read_text(encoding="utf-8-sig")
    # Only reference the installed modules. Keep outputs local.
    marker = r'(load "Promisory\units")'
    if "(defrule" in entry.lower() or entry.count(marker) != 1:
        raise ValueError("Unknown DE loader format")
    for kind, name in re.findall(r'\((load|include)\s+"([^"]+)"\)', entry):
        folder = common / ("ai" if kind == "load" else "xs")
        ref = folder / name.replace("\\", "/")
        ref = ref.with_suffix(".per") if kind == "load" else ref
        if not ref.is_file():
            raise FileNotFoundError(ref)
        if kind == "load":
            body = ref.read_text(encoding="utf8", errors="replace")
            if re.search(r"\b1584[123]\b", body):
                raise ValueError(f"Possible Goal collision: {ref.name}")
    return entry.replace(marker, marker + f"\n#load-if-defined {DIFFICULTIES[difficulty]}\n"
                          + extra + "#end-if\n")


def generate(game, out, policy, difficulty="hardest"):
    dest = out / "AoeBotLab/resources/_common/ai"
    dest.mkdir(parents=True, exist_ok=True)
    variants = {"ABTeacher": None, "ABPrior": policy["initial"]["reply"],
                "ABStudent": policy["learned"]["reply"]}
    for name, reply in variants.items():
        script = wrapper(game, overlay(reply), difficulty)
        if script.count("(") != script.count(")") or max(map(len, script.splitlines())) > 255:
            raise ValueError("Invalid script layout")
        (dest / (name + ".per")).write_text(script, encoding="ascii")
        (dest / (name + ".ai")).write_bytes(b"")
    print(dest, DIFFICULTIES[difficulty])


def parse_log(lines):
    """Accept complete ordered frames only. Discard unrelated DE log text."""
    frame = {}
    dropped = 0
    rows = []
    for line in lines:
        match = re.search(r"\bABT1 (\w+)=(-?\d+)\b", line)
        if not match:
            continue
        key, value = match.groups()
        if key != FIELDS[len(frame)]:
            dropped += 1
            frame = {}
            if key != "start":
                continue
        frame[key] = int(value)
        if key != "end":
            continue
        if (1 <= frame["start"] <= 8 and frame["end"] == frame["start"]
                and 1 <= frame["target"] <= 8 and frame["target"] != frame["start"]
                and frame["seconds"] >= 0 and frame["enemy_id"] in {0, *IDS.values()}
                and all(frame[name] in (0, 1) for name in NAMES)):
            rows.append(dict(player=frame["start"], target=frame["target"],
                             seconds=frame["seconds"], enemy_id=frame["enemy_id"],
                             intents=[name for name in NAMES if frame[name]]))
        else:
            dropped += 1
        frame = {}
    return rows, dropped + int(bool(frame))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--game", type=Path)
    source.add_argument("--log", type=Path, help="Parse labelled DE log lines only")
    parser.add_argument("--out", type=Path, default=ROOT / "build")
    parser.add_argument("--difficulty", choices=DIFFICULTIES,
                        help="Hardest by default when generating. Log annotations must be explicitly supplied.")
    args = parser.parse_args()
    if args.game:
        policy = json.loads((args.out / "policy.json").read_text(encoding="utf8"))
        generate(args.game, args.out, policy["policies"], args.difficulty or "hardest")
    else:
        with args.log.open(encoding="utf8", errors="replace") as handle:
            rows, dropped = parse_log(handle)
        if not rows:
            parser.error("No complete ABTeacher samples found")
        save(args.out / "native-intents.json", dict(source="ABTeacher goal snapshots",
             reported_difficulty=args.difficulty or "unknown",
             dropped_fragments=dropped, rows=rows))
        print(len(rows), "snapshots,", dropped, "invalid fragments")


if __name__ == "__main__":
    main()

"""Offline Castle Age counter experiment. Standard library, Python 3.8+."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
# CombatSim key, DE threat signal, Promisory production intent, exact unit ID
ARMIES = (
    ("knight", "cavalry", "trainknight", 38),
    ("pikeman", "spears", "trainpike", 358),
    ("crossbowman", "archers", "trainarcher", 24),
    ("elite_skirmisher", "skirms", "trainskirm", 6),
)
NAMES = [a[0] for a in ARMIES]
TRAIN = [540, 675, 810, 945, 1080, 1215, 1350, 1485]
TEST = [600, 900, 1200, 1500]
N = len(ARMIES)
HORIZON = 8
FIXTURE = ROOT / "experiments/counters-v1/training.json"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def weak_labels(source):
    """Count threshold associations, NOT decisions of a running game."""
    clean = re.sub(r'"[^"\n]*"|;[^\n]*', '', source.lower())
    signals = [x[1] for x in ARMIES]
    intents = [x[2] for x in ARMIES]
    labels = []
    for idx, rule in enumerate(re.split(r'\(\s*defrule\b', clean)[1:], 1):
        pre, sep, post = rule.partition("=>")
        if not sep:
            continue
        # Only associate one positive intent with a rule. Treat complex
        # guard logic as unknown rather than trying to evaluate the AI.
        actions = set(re.findall(r'\(set-goal\s+(train\w+)\s+yes\s*\)', post))
        if len(actions) != 1 or not actions.issubset(intents):
            continue
        if re.search(r'\(\s*(?:not|nand|nor)\b', pre):
            continue
        action = intents.index(next(iter(actions)))
        matches = re.findall(r'\(strategic-number\s+(\w+)\s+([<>]=?)\s+(\d+)\s*\)', pre)
        for signal, op, value in matches:
            if signal in signals:
                labels.append(dict(rule=idx, signal=signal, comparison=op,
                                   threshold=int(value), intent=NAMES[action]))
    return labels


def prior(labels):
    # At most one vote per rule, signal and direction, irrespective of threshold.
    votes = {(r["rule"], r["signal"], r["comparison"][0], r["intent"]) for r in labels}
    logits = []
    for _, signal, _, _ in ARMIES:
        row = []
        for intent in NAMES:
            count = sum((1 if op == ">" else -1) for _, s, op, a in votes
                        if (signal, intent) == (s, a))
            row.append(math.copysign(math.log1p(abs(count)), count))
        logits.append(row)
    return logits


def add_intents(logits, snapshots):
    """Use only native frames with one known threat and one production flag."""
    ids = [a[3] for a in ARMIES]
    counts = [[0] * N for _ in ARMIES]
    for frame in snapshots:
        if frame["enemy_id"] in ids and len(frame["intents"]) == 1:
            counts[ids.index(frame["enemy_id"])][NAMES.index(frame["intents"][0])] += 1
    if not any(map(sum, counts)):
        raise ValueError("No unambiguous native teacher frames")
    for i in range(N):
        for j in range(N):
            logits[i][j] += math.log1p(counts[i][j])
    return counts


def prepare(game, kernel, out):
    src = game / "resources/_common/ai/Promisory/units.per"
    raw = src.read_bytes()
    labels = weak_labels(raw.decode("utf-8-sig", errors="replace"))
    if not labels:
        raise ValueError("No matching Promisory rules. Check game version.")
    save(out / "teacher.json", {"source": "Promisory/units.per static weak labels",
         "sha256": hashlib.sha256(raw).hexdigest(), "labels": labels})
    payload = dict(armies=NAMES, budgets=TRAIN + TEST)
    data = subprocess.check_output(["node", str(ROOT / "tools/chombat.cjs"), str(kernel)],
                                   input=json.dumps(payload).encode())
    result = json.loads(data)
    if result["patch"] != 188329:
        raise ValueError("Unexpected simulator data version")
    matrices(result["rows"])
    save(out / "duels.json", result)
    return dict(
        source="Promisory static logit prior and Chombat HP margins, not DE match logs",
        chombat="5a4a29534a190aa95f01a4bd237712d6c5b03e48",
        data_patch=result["patch"], units=NAMES, prior=prior(labels),
        n_static_signals=len(labels), n_source_rules=len({row["rule"] for row in labels}),
        margins={str(t): m for t, m in matrices(result["rows"]).items()})


def matrices(rows):
    values = {}
    for row in rows:
        key = row["budget"], row["a"], row["b"]
        if key in values or not -1 <= row["reward"] <= 1:
            raise ValueError("Duplicate or invalid duel")
        values[key] = row["reward"]
    if len(values) != len(TRAIN + TEST) * N * N:
        raise ValueError("Incomplete duel set")
    tables = {}
    for budget in TRAIN + TEST:
        table = [[values[budget, a, b] for b in NAMES] for a in NAMES]
        if any(abs(table[i][j] + table[j][i]) > 1e-7 for i in range(N) for j in range(N)):
            raise ValueError("Swapping armies must invert reward")
        tables[budget] = table
    return tables


def probabilities(row):
    weights = [math.exp(z - max(row)) for z in row]
    return [w / sum(weights) for w in weights]


def greedy(model):
    return [max(range(N), key=row.__getitem__) for row in model]


def episode(table, policy, opponent, rng, training):
    """Repeated matrix game. Neither side observes the other's new choice."""
    a, b = rng.randrange(N), rng.randrange(N)
    trace = []
    for _ in range(HORIZON):
        old_a, old_b = a, b
        # A batch takes time to replace. On locked rounds the old type fights again.
        active, enemy_active = rng.random() < .5, rng.random() < .5
        if active:
            a = rng.choices(range(N), policy[old_b])[0] if training else policy[old_b]
        if enemy_active:
            b = opponent[old_a]
        trace.append((old_b, a, active, table[a][b]))
    return trace


def train(initial, tables, seed, episodes, specialists=False):
    """Tabular REINFORCE with per-observation baseline and frozen snapshots."""
    rng = random.Random(seed)
    model = [row.copy() for row in initial]
    baseline = [0.] * N
    pool = [greedy(initial)]
    for epoch in range(episodes):
        if epoch and epoch % 250 == 0:
            pool.append(greedy(model))
        opponent = rng.choice(pool) if rng.random() < .5 else pool[-1]
        if specialists and rng.random() < .35:
            opponent = [rng.randrange(N)] * N
        policy = [probabilities(row) for row in model]
        trace = episode(tables[rng.choice(TRAIN)], policy, opponent, rng, True)
        future = 0.
        rate = .06 / (1 + epoch / episodes * 4)
        for state, action, active, reward in reversed(trace):
            future = reward + .8 * future
            if not active:
                continue
            advantage = future - baseline[state]
            baseline[state] += .025 * advantage
            for k, prob in enumerate(policy[state]):
                model[state][k] += rate * advantage * ((k == action) - prob)
    return model


def evaluate(model, initial, tables):
    opponents = {"prior": greedy(initial), **{name: [i] * N for i, name in enumerate(NAMES)}}
    scores = {}
    for name, opponent in opponents.items():
        rng = random.Random(1987)
        rewards = [sum(step[3] for step in episode(tables[t], greedy(model), opponent, rng, False))
                   / HORIZON for t in TEST for _ in range(250)]
        scores[name] = round(sum(rewards) / len(rewards), 5)
    return scores


def compare(init, tables, seed, episodes, repeats):
    # Compare to direct best responses. Only evaluation sees held-out budgets.
    direct = [[sum(tables[b][a][s] for b in TRAIN) / len(TRAIN)
               for a in range(N)] for s in range(N)]
    reference = greedy(direct)
    models = {"initial": init, "direct": direct}
    counts = {}
    for size in ([250, episodes] if repeats > 1 else [episodes]):
        matches = {}
        for key in ["cold_league", "self_play", "learned"]:
            start = [[0.] * N for _ in ARMIES] if key == "cold_league" else init
            matches[key] = 0
            for i in range(repeats):
                model = train(start, tables, seed + i, size, specialists=key != "self_play")
                matches[key] += int(greedy(model) == reference)
                if i == 0 and size == episodes:
                    models[key] = model
        counts[str(size)] = matches
    policies = {}
    for key, model in models.items():
        policies[key] = dict(reply=dict(zip(NAMES, [NAMES[i] for i in greedy(model)])),
                             logits=[[round(v, 6) for v in row] for row in model],
                             mean_hp_margin=evaluate(model, init, tables))
    return policies, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=Path, help="Recompute prior from the local DE installation")
    parser.add_argument("--kernel", type=Path, help="Compiled Chombat directory")
    parser.add_argument("--out", type=Path, default=ROOT / "build")
    parser.add_argument("--intents", type=Path, help="Optional native-intents.json from generate.py")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if bool(args.game) != bool(args.kernel):
        parser.error("Supply both --game and --kernel or neither")
    if args.game:
        data = prepare(args.game, args.kernel, args.out)
        save(args.out / "training.json", data)
    else:
        data = json.loads(FIXTURE.read_text(encoding="utf8"))
    if data["units"] != NAMES:
        raise ValueError("Unexpected unit order in fixture")
    tables = matrices([dict(budget=int(t), a=NAMES[i], b=NAMES[j], reward=v)
                       for t, m in data["margins"].items()
                       for i, row in enumerate(m) for j, v in enumerate(row)])
    init = data["prior"]
    counts = None
    if args.intents:
        source = json.loads(args.intents.read_text(encoding="utf8"))
        if source.get("source") != "ABTeacher goal snapshots":
            parser.error("Expected ABTeacher snapshots")
        counts = add_intents(init, source["rows"])
    seed, episodes = 103109, 10000
    policies, matches = compare(init, tables, seed, episodes, args.repeats)
    report = dict(units=NAMES, n_static_signals=data["n_static_signals"],
                  n_source_rules=data["n_source_rules"], n_duels=len(tables)*N*N,
                  data_patch=data["data_patch"], seed=seed, episodes=episodes, rounds=HORIZON,
                  train_budgets=TRAIN, test_budgets=TEST, native_counts=counts,
                  repeats=args.repeats, exact_matches_to_direct=matches, policies=policies)
    save(args.out / "policy.json", report)
    for key, model in report["policies"].items():
        print(key, model["reply"], model["mean_hp_margin"])


if __name__ == "__main__":
    main()

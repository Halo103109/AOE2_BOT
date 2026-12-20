"""Compare terminal objectives with the same observations, teachers and search budget."""
from __future__ import annotations

from itertools import product
from statistics import mean

from training.sim_lab import learning
from training.sim_lab.environment import ATTACK, WITHDRAW, HIDDEN, Task, cases

OBJECTIVES = ("hp", "attrition", "replacement")
CONTROLS = {
    "charge": [ATTACK]*HIDDEN,
    "retreat": [WITHDRAW]*HIDDEN,
    "teacher": [learning.teacher(i) for i in range(HIDDEN)],
}


def layouts(plan, split):
    group = plan[split]
    cells = product(group["opponents"], group["distances"], range(group["replicates"]))
    return [dict(id=f"{split}-{i:03}", split=split, seed=group["seed_start"]+i,
                 opponent=kind, distance=distance) for i, (kind, distance, _) in enumerate(cells)]


def validate(plan):
    arena, algo = plan["arena"], plan["evolution"]
    horizons = [arena["horizon_s"], arena["extended_s"]]
    if (plan["schema"] != "reward-probe.v1" or plan["purpose"] != "offline_reward_diagnostic"
            or arena["hero"] != "knight" or tuple(plan["objectives"]) != OBJECTIVES
            or plan["gold_weights"] != [.5, 1, 2] or len(plan["seeds"]) < 2
            or algo["population"] < 4 or algo["rounds"] < 1 or not 0 <= algo["mutation"] <= 1
            or not 0 < horizons[0] < horizons[1] or not 0 <= arena["jitter"] <= .45
            or arena["decision_s"] <= 0 or any(h % arena["decision_s"] for h in horizons)):
        raise ValueError("unexpected reward experiment configuration")
    for key, kinds in (("train", {"pikeman", "crossbowman"}),
                       ("blind", {"pikeman", "crossbowman", "spearman", "idle_villager"})):
        group = plan[key]
        if (set(group["opponents"]) != kinds or len(group["opponents"]) != len(kinds)
                or not group["distances"] or len(group["distances"]) != len(set(group["distances"]))
                or group["replicates"] < 1):
            raise ValueError("invalid layout group")
    seeds = list(plan["seeds"])+[r["seed"] for s in ("train", "blind") for r in layouts(plan, s)]
    if len(set(seeds)) != len(seeds) or any(type(n) is not int or n < 0 for n in seeds):
        raise ValueError("optimizer and arena seeds must be distinct")
    # Each side can move by one jitter radius horizontally at spawn.
    if any(abs(a-b) <= 4*arena["jitter"] for a in plan["train"]["distances"]
           for b in plan["blind"]["distances"]):
        raise ValueError("training and blind start intervals overlap")


def outcomes(task, family, episode):
    """The referee reconstructs integer damage, never providing it to the policy."""
    hero = task.rules.types["knight"]
    kind = family["opponent"]
    target = task.rules.types["villager" if kind == "idle_villager" else kind]
    own, enemy = episode["own_loss_bp"], episode["enemy_loss_bp"]

    def fraction(bp, unit):
        loss = round(bp*unit.hp/10000)
        if not 0 <= loss <= unit.hp or int(10000*loss/unit.hp) != bp:
            raise ValueError("this probe requires integer damage and base HP")
        return loss/unit.hp

    taken, dealt = fraction(own, hero), fraction(enemy, target)
    vector = [b*dealt-a*taken for a, b in zip(hero.cost, target.cost)]
    if (abs(sum(vector)-episode["value_delta"]) > .000501 or episode["score_bp"] != enemy-own
            or sum(t["reward_bp"] for t in episode["transitions"]) != enemy-own):
        raise ValueError("inconsistent terminal exchange")
    killed, dead = enemy == 10000, own == 10000
    replacement = [b*killed-a*dead for a, b in zip(hero.cost, target.cost)]
    weighted = [round(sum(vector)+(g-1)*vector[2], 3) for g in task.plan["gold_weights"]]
    # Rankings are compared within an objective only. No per-tick survival bonus.
    rewards = dict(hp=enemy-own, attrition=round(1000*episode["value_delta"]),
                   replacement=sum(replacement))
    return dict(rewards=rewards, attrition=[round(v, 6) for v in vector],
                replacement=replacement, weighted=weighted, kill=killed, death=dead,
                unhurt=not (own or enemy),
                visible_retreat=any(t["action"] == WITHDRAW and t["obs"]["enemy"] is not None
                                    for t in episode["transitions"]))


def subset(plan, split, horizon):
    """Keep the blind conditions outside both the teacher and optimizer."""
    task = {k: plan[k] for k in ("teacher", "q", "evolution", "gold_weights")}
    task.update(families=layouts(plan, split), arena=dict(plan["arena"], horizon_s=horizon))
    return task


def sample_id(case, horizon, genome):
    # sim_lab.observe uses bit 2 exclusively for pikemen. With one opponent,
    # only four of the eight visible states can occur. HIDDEN always retreats.
    family, reverse = case
    start = 4 if family["opponent"] == "pikeman" else 0
    bits = "".join(str(v) for v in genome[start:start+4])
    return f'{family["id"]}/{int(reverse)}/{horizon}/{bits}'


def collect(task, case, genome, data):
    name = sample_id(case, task.plan["arena"]["horizon_s"], genome)
    if name not in data:
        episode = task.play(case, genome.__getitem__)
        episode.update(outcomes(task, case[0], episode))
        data[name] = episode
    for t in data[name]["transitions"]:
        state = t["obs"]["state"]
        if state != HIDDEN and bool(state & 4) != (case[0]["opponent"] == "pikeman"):
            raise ValueError("state encoding no longer supports the four-bit cache")
        if t["action"] != (WITHDRAW if state == HIDDEN else genome[state]):
            raise ValueError("cached action does not match the requested policy")
    return name


def training_data(plan):
    """One deterministic arena table. Selection only sees queried candidates' returns."""
    task = Task(subset(plan, "train", plan["arena"]["horizon_s"]))
    data = {}
    for case in cases(task.plan, "train"):
        for half in product((ATTACK, WITHDRAW), repeat=4):
            collect(task, case, half+half, data)
    return data


class Fitness:
    def __init__(self, plan, data, seed, objective):
        self.plan = dict(subset(plan, "train", plan["arena"]["horizon_s"]), rng_seed=seed)
        self.data = data
        self.objective = objective

    def play(self, case, decide):
        genome = [decide(i) for i in range(HIDDEN)]
        sample = sample_id(case, self.plan["arena"]["horizon_s"], genome)
        # generation() uses score_bp as its generic integer fitness field.
        return dict(sample=sample, score_bp=self.data[sample]["rewards"][self.objective])


def start(plan):
    prior, demos = {}, None
    for seed in plan["seeds"]:
        task = Task(dict(subset(plan, "train", plan["arena"]["horizon_s"]), rng_seed=seed))
        initial, logs = learning.warm_start(task)
        if demos is not None and logs != demos:
            raise ValueError("teacher examples changed across optimizers")
        demos = logs
        prior[str(seed)] = {key: initial["population"] for key in OBJECTIVES}
    return prior, demos


def advance(plan, data, populations, stage):
    children, logs = {}, {}
    for seed in plan["seeds"]:
        key = str(seed)
        children[key], logs[key] = {}, {}
        for objective in OBJECTIVES:
            task = Fitness(plan, data, seed, objective)
            kids, details = learning.generation(task, populations[key][objective], stage)
            children[key][objective], logs[key][objective] = kids, details
    return children, logs


def selected(populations):
    # Children at index zero are the last evaluated generation's retained champions.
    return {f"{seed}/{objective}": entries[objective][0]
            for seed, entries in populations.items() for objective in OBJECTIVES}


def audit_search(plan, data, frozen):
    """Post-selection exhaustive check on TRAIN only. This cannot replace a champion."""
    result = {}
    for key in OBJECTIVES:
        task = Fitness(plan, data, plan["seeds"][0], key)

        def score(genome):
            return sum(task.play(c, genome.__getitem__)["score_bp"] for c in cases(task.plan, "train"))

        scores = [score(bits) for bits in product((ATTACK, WITHDRAW), repeat=HIDDEN)]
        best = max(scores)
        obtained = [score(frozen[f"{s}/{key}"]) for s in plan["seeds"]]
        result[key] = dict(optimum=best, tied_genomes=scores.count(best), seed_scores=obtained,
                           optimal_seeds=obtained.count(best))
    return result


def evaluate(plan, frozen):
    """Generate fresh blind episodes only after all optimizer states have been frozen."""
    arena = plan["arena"]
    data, references = {}, {}
    for duration in (arena["horizon_s"], arena["extended_s"]):
        task = Task(subset(plan, "blind", duration))
        for name, genome in {**CONTROLS, **frozen}.items():
            references.setdefault(name, {})[str(duration)] = [
                collect(task, case, genome, data) for case in cases(task.plan, "blind")]
    return dict(data=data, references=references)


def metrics(rows):
    def avg(f):
        return round(mean(f(row) for row in rows), 3)

    def count(f):
        return sum(bool(f(row)) for row in rows)

    return dict(n=len(rows), hp_bp=avg(lambda r: r["score_bp"]),
                weighted=[avg(lambda r: r["weighted"][i]) for i in range(3)],
                vector=[avg(lambda r: r["attrition"][i]) for i in range(4)],
                replacement=avg(lambda r: r["rewards"]["replacement"]),
                positive_hp_negative_value=count(lambda r: r["score_bp"] > 0 and r["value_delta"] < 0),
                killed=count(lambda r: r["kill"]), died=count(lambda r: r["death"]),
                low_hp_survivor=count(lambda r: 9000 <= r["own_loss_bp"] < 10000),
                timeout=count(lambda r: r["status"] == "timeout"),
                unhurt=count(lambda r: r["unhurt"]), withdrew=count(lambda r: r["visible_retreat"]))


def summarize(plan, evaluation):
    names = {key: [f"{s}/{key}" for s in plan["seeds"]] for key in OBJECTIVES}
    names.update({k: [k] for k in CONTROLS})
    kinds = {r["id"]: r["opponent"] for r in layouts(plan, "blind")}
    short, long = [str(plan["arena"][key]) for key in ("horizon_s", "extended_s")]
    data = evaluation["data"]

    def rows(name, window):
        return [data[k] for k in evaluation["references"][name][window]]

    def prefix(row):
        cutoff = plan["arena"]["horizon_s"]*plan["arena"]["hz"]
        return [(t["tick"], t["obs"], t["action"]) for t in row["transitions"] if t["tick"] < cutoff]

    report, seeds = {}, {}
    for key, policies in names.items():
        brief = [row for p in policies for row in rows(p, short)]
        extra = [row for p in policies for row in rows(p, long)]
        if any((a["family"], a["reverse"]) != (b["family"], b["reverse"])
               for a, b in zip(brief, extra, strict=True)):
            raise ValueError("unpaired time comparison")
        summary = dict(prefix_changes=sum(prefix(a) != prefix(b) for a, b in zip(brief, extra)),
                       initially_unhurt=sum(r["unhurt"] for r in brief),
                       later_hurt=sum(a["unhurt"] and b["own_loss_bp"] > 0 for a, b in zip(brief, extra)),
                       later_dead=sum(a["unhurt"] and b["death"] for a, b in zip(brief, extra)))
        for window, trials in ((short, brief), (long, extra)):
            pairs = list(zip(trials[::2], trials[1::2], strict=True))
            if any(a["family"] != b["family"] or a["reverse"] or not b["reverse"] for a, b in pairs):
                raise ValueError("unpaired side comparison")
            summary[window] = dict(
                pairs=len(pairs),
                side_outcomes=sum((a["status"], a["own_loss_bp"], a["enemy_loss_bp"]) !=
                                  (b["status"], b["own_loss_bp"], b["enemy_loss_bp"]) for a, b in pairs),
                side_trajectories=sum(a["transitions"] != b["transitions"] for a, b in pairs),
                opponents={kind: metrics([r for r in trials if kinds[r["family"]] == kind])
                           for kind in plan["blind"]["opponents"]})
            if key in OBJECTIVES:
                seeds.setdefault(key, {})[window] = [
                    metrics([r for r in rows(p, window) if kinds[r["family"]] == "pikeman"])
                    for p in policies]
        report[key] = summary
    return report, seeds

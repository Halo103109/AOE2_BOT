"""Deterministic, synthetic control probes. No game, replay, fit or match outcome."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from random import Random

from tools import learned_actor, learned_guard as guard, learned_link as link
from tools import learned_priority as policy, learned_reference as reference
from tools import learned_trace as tr, learned_vm

CHECKS = link.LOCK.with_name('ab-core-learn-probes-061.json')
# Defined independently of the emitter, using the training-era kernel only
# to generate internally consistent fixture masks. The PER uses engine facts.
TYPES = (38, 358, 24, 6, 93, 4, 7)
UNITS = ('knight', 'pikeman', 'crossbowman', 'elite_skirmisher', 'spearman', 'archer', 'skirmisher')
LINES = (38, 93, 4, 7)
TECH = (197, 100, 98)
SITES = (2, 0, 1, 1, 0, 1, 1)
BUILDINGS = ('barracks', 'archery-range', 'stable')
STOCK = {'food': [60, 100, 160, 210, 300], 'wood': [35, 60, 120, 230, 350],
         'gold': [45, 75, 90, 130, 165, 220]}
ROSTER = json.loads((link.core.ROOT / 'experiments/lines-v1/kernel.json').read_bytes())['roster']
# e = mutual enemy, a = mutual ally, n = neutral, x = one-way, - = absent.
LAYOUTS = {'e': 'lines', 'a-e-e': 'lines', 'ee': 'general', 'ea': 'general',
           'eee': 'general', 'eexan': 'general', 'eeee': 'crowd', 'eeeeeee': 'crowd'}
MODES = {'general': 1, 'crowd': 2, 'lines': 3}


@dataclass(frozen=True)
class Scene:
    others: str = 'e'
    seat: int = 1
    stock: tuple = (300, 350, 220)
    own: tuple = (0,) * 7
    seen: tuple = (0,) * 7
    upgraded: tuple = (True,) * 3
    # 0 absent, 1 foundation, 2 completed, 3 completed plus foundation.
    sites: tuple = (2, 2, 2)
    busy: tuple = (False,) * 3
    disabled: tuple = (False,) * 7
    halberdiers: int = 0
    donjon: int = 0
    camels: int = 0


def game_facts(scene):
    facts, x = {}, {}
    seats = iter(scene.others)
    target = 0
    for n in range(1, 9):
        seat = '*' if n == scene.seat else next(seats, '-')
        if not target and seat == 'e':
            target = n
        facts[f'(player-number {n})'] = seat == '*'
        facts[f'(player-in-game {n})'] = seat != '-'
        for word, code in (('enemy', 'e'), ('ally', 'a')):
            facts[f'(players-stance {n} {word})'] = seat == code
            facts[f'(stance-toward {n} {word})'] = seat == code or (seat == 'x' and code == 'e')
    for name, value in zip(STOCK, scene.stock, strict=True):
        x[name] = value
        for threshold in STOCK[name]:
            facts[f'({name}-amount >= {threshold})'] = value >= threshold
    for field, native in (('own', 'unit-type-count'), ('seen', 'players-unit-type-count target-player')):
        for name, number, value in zip(UNITS, TYPES, getattr(scene, field), strict=True):
            x[field + '_' + name] = value
            for cut in (1, 3, 6):
                facts[f'({native} {number} >= {cut})'] = value >= cut
    lines = {'spearman-line': scene.seen[4] + scene.seen[1] + scene.halberdiers,
             'donjon-spearman-line': scene.donjon, 'camel-rider-line': scene.camels}
    for line, count in lines.items():
        facts[f'(players-unit-type-count target-player {line} < 3)'] = count < 3
    for b, value in zip(BUILDINGS, scene.sites, strict=True):
        x['complete_' + b] = int(value >= 2)
        x['foundation_' + b] = int(value == 1)
        facts[f'(building-type-count {b} >= 1)'] = value >= 2
        facts[f'(building-type-count {b} < 1)'] = value < 2
        facts[f'(building-type-count-total {b} >= 1)'] = value > 0
    trainable, ready, researched, legal = set(), set(), set(), {'wait'}
    for i, (name, unit, site, row) in enumerate(zip(UNITS, TYPES, SITES, ROSTER, strict=True)):
        tr.need(name == row['name'], 'fixture kernel')
        free = scene.sites[site] >= 2 and not scene.busy[site]
        unlocked = i == 0 or scene.upgraded[(i - 1) % 3] == (i < 4)
        def affordable(field):
            return free and not scene.disabled[i] and all(
                cost <= have for cost, have in zip(row[field], scene.stock, strict=True))
        train = unlocked and affordable('cost')
        research = False
        if 0 < i < 4:
            research = not unlocked and affordable('upgrade')
            if unlocked:
                researched.add(name)
            x['ready_' + name] = int(unlocked)
            facts[f'(research-completed {TECH[i-1]})'] = unlocked
            facts[f'(can-research {TECH[i-1]})'] = research
        x['available_' + name] = int(train or research)
        if train or research:
            legal.add(name)
        facts[f'(can-train {unit})'] = train
        base = LINES[0 if i == 0 else 1 + (i - 1) % 3]
        if train:
            trainable.add(base)
        if free:
            ready.add(base)
    for line in LINES:
        facts[f'(up-can-train _true_ c: {line})'] = line in trainable
        facts[f'(up-train-site-ready c: {line})'] = line in ready
    facts.update({'(current-age < castle-age)': False, '(town-under-attack)': False,
                  '(player-in-game target-player)': bool(target),
                  '(stance-toward target-player enemy)': bool(target),
                  '(players-stance target-player enemy)': bool(target)})
    return facts, x, legal, researched, trainable, ready, target


@lru_cache(maxsize=3)
def weights(mode):
    # The original NumPy inference path is independent from learned_actor.
    from training import lines, production
    path = link.core.ROOT / learned_actor.POLICIES[mode][0]
    if mode == 'lines':
        return lines.FIELDS, lines.INDEX, lines.THRESHOLDS, lines.load_actor(path)
    return (production.COLUMNS, production.INDEX, production.THRESHOLDS,
            production.quantize(production.from_file(path)))


@lru_cache(maxsize=3)
def actor(mode):
    return learned_actor.load_actor(mode)


def training_scores(mode, x):
    import numpy as np
    fields, index, thresholds, matrix = weights(mode)
    inputs = np.array([x[k] for k in fields], dtype=np.int32)
    features = np.r_[True, inputs[index] >= thresholds]
    return tuple(map(int, features @ matrix))


def queue(ids=LINES, negative=()):
    base = [74] * (16 - len(ids)) + list(ids)
    return [(unit, i - 4, -1 if i in negative else i + 2) for i, unit in enumerate(base)]


def memory(rows):
    # Start deliberately dirty, as if a different mode had run before this one.
    state = dict.fromkeys(range(12000, 12032), 999999)
    state.update({policy.NEXT: -1, tr.CLOCK: 600, tr.TARGET: 0})
    for i, row in enumerate(rows):
        for start, value in zip((409, 426, 444), row):
            state[start + i] = value
    return state


def evaluate(trace, scene, rows):
    facts, x, legal, researched, trainable, ready, enemy = game_facts(scene)
    mode = LAYOUTS[scene.others]
    trained = actor(mode)
    observed = {f.split('>=')[0]: x[f.split('>=')[0]] for f in trained.features[1:]}
    valid = legal.intersection(trained.actions)
    scores = training_scores(mode, x)
    pick = max((a for a in trained.actions if a in valid), key=dict(zip(trained.actions, scores)).get)
    tr.need(scores == trained.scores(observed) and pick == trained.choose(observed, valid), 'actor')
    state = memory(rows)
    state[tr.ENEMY] = enemy
    result = trace.run(link.ENTRY, state, facts) if trace else learned_vm.run(policy.decision(), state, facts)
    if trace:
        tr.need(result[tr.TARGET] == state[tr.TARGET] and result[tr.ENEMY] == enemy, 'target restore')
        tr.need(result[policy.NEXT] == state[tr.CLOCK] + 15, 'clock update')
    tr.need(result[12000] == MODES[mode], 'layout')
    by_action = dict(zip(trained.actions, scores))
    for i, name in enumerate((*UNITS, 'wait')):
        tr.need(result[12010 + i] == by_action.get(name, -(2**30)), 'score ' + name)
    tr.need(result[policy.PICK] == (*UNITS, 'wait').index(pick) + 1, 'masked winner')
    veto = pick == 'knight' and (scene.donjon >= 3 or scene.camels >= 3 or
                                 scene.seen[1] + scene.seen[4] + scene.halberdiers >= 3)
    args = (rows, 'wait' if veto else pick, researched, trainable, ready)
    order = reference.apply_order(*args)
    expected = reference.choose_slot(*args)
    for i, row in enumerate(order):
        tr.need(tuple(result[start + i] for start in (409, 426, 444)) == row, 'row integrity')
    tr.need(result[policy.SWAPPED] == (-1 if expected is None else expected), 'promotion')
    if trace:
        tr.need(trace.first(result) == (order[15][0], order[15][2]), 'native argument')
    return dict(pick=pick, before=rows[-1][0], after=order[-1][0],
                changed=expected is not None, veto=veto, scores=scores)


def scenes(n=1536):
    """A reproducible stress panel, not a naturally distributed match sample."""
    rnd = Random(6116)
    for layout in LAYOUTS:
        for i in range(n):
            order = list(LINES)
            rnd.shuffle(order)
            if i % 7 == 0:
                order[-1] = 74  # a protected alternative
            if i % 11 == 0:
                order[1] = order[0]  # duplicates
            rows = queue(order, {j for j in range(12, 16) if rnd.randrange(8) == 0})
            stock = tuple(max(0, rnd.choice(cuts) + rnd.choice((-1, 0, 1))) for cuts in STOCK.values())
            completed = i % 3 == 0
            scene = Scene(others=layout, seat=i % 8 + 1, stock=stock,
                          own=tuple(rnd.randrange(8) for _ in UNITS),
                          seen=tuple(rnd.choice((0, 0, 1, 2, 3, 5, 6)) for _ in UNITS),
                          upgraded=tuple(completed or rnd.randrange(2) == 1 for _ in TECH),
                          sites=tuple(2 if completed else rnd.choice((0, 1, 2, 2, 2, 3)) for _ in SITES[:3]),
                          busy=tuple(not completed and rnd.randrange(6) == 0 for _ in TECH),
                          disabled=tuple(not completed and rnd.randrange(8) == 0 for _ in UNITS),
                          halberdiers=3 if i % 16 == 1 else 0, donjon=3 if i % 29 == 3 else 0,
                          camels=3 if i % 17 == 2 else 0)
            yield scene, rows


def controls(trace):
    facts, *_, target = game_facts(Scene())
    row = memory(queue())
    row[tr.ENEMY] = target
    row[tr.TARGET] = 7
    # Valid clock and target are also exercised on either side of the cooldown.
    result = trace.run(link.ENTRY, row, facts)
    tr.need(result[tr.TARGET] == 7 and result[policy.NEXT] == 615, 'scratch target')
    at_edge = trace.run(link.ENTRY, {**result, tr.CLOCK: 615}, facts)
    tr.need(at_edge[policy.NEXT] == 630, 'exact interval')
    for change, overrides in (
        ({policy.NEXT: 601}, {}), ({tr.ENEMY: -1}, {}), ({tr.ENEMY: 9}, {}),
        ({}, {'(town-under-attack)': True}), ({}, {'(current-age < castle-age)': True}),
        ({}, {'(player-in-game target-player)': False}),
        ({}, {'(players-stance target-player enemy)': False}),
        ({}, {'(stance-toward target-player enemy)': False}),
    ):
        before = {**row, **change}
        after = trace.run(link.ENTRY, before, {**facts, **overrides})
        for key in before.keys() - {policy.NOW, policy.SAVED}:
            tr.need(after[key] == before[key], 'guard failed')
    tr.need(trace.run(None, row, {}) == row, 'normal fallthrough')
    return 11


def defensive(trace):
    # One-axis distances, exact integers. The shim does not approximate
    # rounding at a diagonal or the original state's final movement choices.
    state = {344: 1, 345: 38, 346: 38, 374: 0, 363: 1000, 364: 1000,
             15950: 1600, 15951: 1000, 15901: 109, 15938: 600, 15942: 109,
             guard.SIGNAL: 0, guard.DISTANCE: 0}
    cases = [
        ({}, True), ({15950: 1601}, False), ({15950: 1599}, True),
        ({15901: 952, 15942: 79}, True), ({15901: 952, 15942: 234}, False),
        ({15901: 82, 15942: 82}, False), ({344: 2}, False), ({345: 74}, False),
        ({346: 283}, False), ({374: 1}, False), ({15938: 0}, False), ({363: -1}, False),
        ({15950: -1}, False)]
    for change, expected in cases:
        result = trace.run(guard.OBSERVE, {**state, **change}, {'(town-under-attack)': False})
        tr.need(result[guard.SIGNAL] == int(expected), 'defense detector')
        for flag in (0, 4):
            requested = trace.run(guard.APPLY, {**result, tr.FLAG: flag}, {})
            tr.need(requested[tr.FLAG] == (4 if expected else flag), 'withdrawal request')
    home = trace.run(guard.OBSERVE, state, {'(town-under-attack)': True})
    tr.need(home[guard.SIGNAL] == 0, 'home exception')
    # Last target was out of range, next one is not a supported defense.
    one = trace.run(guard.OBSERVE, {**state, 15938: 599}, {'(town-under-attack)': False})
    two = trace.run(guard.OBSERVE, {**one, 15901: 82, 15938: 999}, {'(town-under-attack)': False})
    tr.need(two[guard.SIGNAL] == 0, 'stale defense distance')
    return len(cases) + 2


def examples(trace):
    samples = {}
    for label, slot in (('knight', 0), ('crossbowman', 2)):
        scene = Scene(stock=(60, 35, 75), seen=tuple(6 * int(i == slot) for i in range(7)))
        samples[label] = evaluate(trace, scene, queue())
    tr.need([samples[k]['after'] for k in samples] == [93, 38], 'counterfactual result')
    samples['rich_against_pikes'] = evaluate(trace, Scene(seen=(0, 6, 0, 0, 0, 0, 0)), queue())
    check = samples['rich_against_pikes']
    tr.need(check['veto'] and not check['changed'], 'anti-spear veto')
    return json.loads(json.dumps(samples))


def compare_veto(trace, scene, rows, record):
    """Same synthetic rows and scores, varying only the three promotion gates."""
    if record['pick'] != 'knight':
        return (record['changed'],) * 3
    facts, _, _, researched, trainable, ready, target = game_facts(scene)
    expected = reference.choose_slot(rows, 'knight', researched, trainable, ready) is not None
    gates = [f'(players-unit-type-count target-player {name} < 3)'
             for name in ('spearman-line', 'donjon-spearman-line', 'camel-rider-line')]
    earlier = max(scene.seen[1], scene.seen[4], scene.halberdiers) < 3
    observed = []
    state = memory(rows)
    state[tr.ENEMY] = target
    for allowed in (True, earlier):
        changes = dict.fromkeys(gates, allowed)
        out = trace.run(link.ENTRY, state, {**facts, **changes})
        tr.need(out[policy.PICK] == 1 and tuple(out[n] for n in range(12010, 12018)) ==
                tuple(record['scores'][:-1]) + (-(2**30),) * (8 - len(record['scores'])) +
                (record['scores'][-1],), 'veto must never change scores')
        promoted = out[policy.SWAPPED] >= 0
        tr.need(promoted == (expected and allowed), 'ablation order')
        observed.append(promoted)
    tr.need(not record['changed'] or all(observed), 'veto added a promotion')
    return (*observed, record['changed'])


def audit(blob):
    raw = link.native_zip.read_zip(blob, link.NAME)[link.NAME + '.per']
    trace = tr.Trace(raw)
    report = dict(schema='ab.learn.probes.v1', zip_sha256=link.sha256(blob).hexdigest(),
                  controls=controls(trace), defensive=defensive(trace), examples=examples(trace),
                  seed=6116, layouts={}, order_changes=Counter())
    for scene, rows in scenes():
        stats = report['layouts'].setdefault(scene.others,
            dict(mode=LAYOUTS[scene.others], rows=0, changed=0, veto_signals=0, choices=Counter()))
        record = evaluate(trace, scene, rows)
        for key, changed in zip(('no_veto', 'individual_spear_tiers', 'live_lines'),
                                compare_veto(trace, scene, rows, record), strict=True):
            report['order_changes'][key] += int(changed)
        stats['rows'] += 1
        stats['changed'] += int(record['changed'])
        stats['veto_signals'] += int(record['veto'])
        stats['choices'][record['pick']] += 1
    for layout in report['layouts'].values():
        tr.need(0 < layout['changed'] < layout['rows'], 'variation')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=link.ARCHIVE)
    args = parser.parse_args(argv)
    result = audit(args.archive.read_bytes())
    if result != json.loads(CHECKS.read_bytes()):
        parser.error('probe results differ from the reviewed release')
    print(json.dumps(result['layouts'], sort_keys=True))


if __name__ == '__main__':
    main()

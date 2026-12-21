"""Limit learned production decisions to a permutation of AB-Core's land queue.

The original script sorts three parallel arrays and iterates slots 15 down to
0. Slot 15 is special: unlike other slots it can run even when its adjusted
demand is negative. Never move such a row. No direct train/research actions.
"""
from __future__ import annotations

from tools import learned_facts, learned_route, learned_scores

# Absolute goals of this single pinned DE build. Checked again when linking.
TYPE, DEFICIT, WEIGHTED = 409, 426, 444
COLUMNS = (TYPE, DEFICIT, WEIGHTED)
TOP = 15
MODE = 12000
PICK, BEST, TOP_OK, WANT, SWAPPED, TEMP = range(12018, 12024)
NOW, NEXT = 12024, 12025
PERIOD = 15
ACTIONS = ('knight', 'pikeman', 'crossbowman', 'elite_skirmisher',
           'spearman', 'archer', 'skirmisher', 'wait')
BASE = {'pikeman': 'spearman', 'crossbowman': 'archer', 'elite_skirmisher': 'skirmisher'}
LINES = {'knight': 38, 'spearman': 93, 'archer': 4, 'skirmisher': 7}
TECH = {'pikeman': 197, 'crossbowman': 100, 'elite_skirmisher': 98}


def rule(conditions, actions):
    if not conditions or not actions or len(actions) + len(conditions) > 16:
        raise ValueError('empty or oversized generated rule')
    return '(defrule\n    ' + '\n    '.join([*conditions, '=>', *actions]) + '\n)\n'


def put(goal, value):
    return f'(set-goal {goal} {value})'


def copy(dest, src):
    return f'(up-modify-goal {dest} g:= {src})'


def can_order(unit_id):
    # Only concrete positive IDs reach train-site-ready. Keep the exact
    # escrow mode used by the DUC executor, without queuing an order here.
    return [f'(up-train-site-ready c: {unit_id})',
            f'(up-can-train _true_ c: {unit_id})']


def select():
    """Masked, stable argmax. A research win or wait defers to AB-Core."""
    slots = learned_scores.SLOTS
    if slots != dict(zip(ACTIONS, range(12010, 12018))):
        raise ValueError('score destinations changed')
    parts = [rule(['(true)'], [put(BEST, -(2**30)), put(PICK, 0),
                               put(TOP_OK, 0), put(WANT, 0), put(SWAPPED, -1)])]
    for code, name in enumerate(ACTIONS, 1):
        available = () if name == 'wait' else learned_facts.predicate('available_' + name + '>=1')
        gates = [f'(up-compare-goal {MODE} c:> 0)',
                 f'(up-compare-goal {slots[name]} g:> {BEST})', *available]
        parts.append(rule(gates, [copy(BEST, slots[name]), put(PICK, code)]))
    for code, name in enumerate(ACTIONS[:-1], 1):
        base = BASE.get(name, name)
        unit = LINES[base]
        gates = [f'(goal {PICK} {code})']
        if name in BASE:
            gates.append(f'(research-completed {TECH[name]})')
        parts.append(rule([*gates, *can_order(unit)], [put(WANT, unit)]))
    return ''.join(parts)


def reorder():
    """Exchange entire records, at most once, and only inside the active list."""
    parts = []
    for unit in LINES.values():
        parts.append(rule([f'(goal {TYPE + TOP} {unit})',
                           f'(up-compare-goal {WEIGHTED + TOP} c:>= 0)',
                           *can_order(unit)], [put(TOP_OK, 1)]))
    for i in reversed(range(TOP)):
        gates = [f'(goal {TOP_OK} 1)', f'(goal {SWAPPED} -1)',
                 f'(up-compare-goal {WANT} c:> 0)',
                 f'(up-compare-goal {TYPE + TOP} g:!= {WANT})',
                 f'(up-compare-goal {TYPE + i} g:== {WANT})',
                 f'(up-compare-goal {WEIGHTED + i} c:>= 0)']
        actions = []
        for col in COLUMNS:
            actions += [copy(TEMP, col + i), copy(col + i, col + TOP), copy(col + TOP, TEMP)]
        parts.append(rule(gates, [*actions, put(SWAPPED, i)]))
    return ''.join(parts)


def decision():
    """Pure production fragment, run after the target and clock checks."""
    return ''.join(part.strip() + '\n' for part in (
        learned_route.render(), learned_scores.render(), select(), reorder()))


def block(resume):
    """Run at most once per actor interval and return to the original iterator."""
    back = f'(up-jump-direct c: {resume})'
    skip = [f'(up-compare-goal {NOW} g:< {NEXT})',
            '(current-age < castle-age)', '(town-under-attack)',
            '(up-compare-sn sn-target-player c:< 1)',
            '(up-compare-sn sn-target-player c:> 8)',
            '(not (player-in-game target-player))',
            '(not (stance-toward target-player enemy))',
            '(not (players-stance target-player enemy))']
    parts = [rule(['(true)'], [f'(up-get-fact 0 0 {NOW})'])]
    parts.extend(rule([condition], [back]) for condition in skip)
    parts += [rule(['(true)'], [copy(NEXT, NOW), f'(up-modify-goal {NEXT} c:+ {PERIOD})']),
              decision(), rule(['(true)'], [back])]
    return ''.join(parts)

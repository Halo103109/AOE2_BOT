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
    # Base and upgraded actions reach the same queue ID. The select gates
    # already forbid a base action after research. Combine these paths here,
    # keeping research wins (not yet trainable) out of the queue.
    for base, unit in LINES.items():
        pick = f'(goal {PICK} {ACTIONS.index(base) + 1})'
        if base == 'knight':
            gates = [pick]
            # A hand-written veto on promotion only. Query lines, including
            # tiers not represented in the PPO features. Never cancel orders.
            gates.extend(f'(players-unit-type-count target-player {line} < 3)'
                         for line in ('spearman-line', 'donjon-spearman-line', 'camel-rider-line'))
        else:
            upgrade = next(k for k, v in BASE.items() if v == base)
            upgraded = f'(goal {PICK} {ACTIONS.index(upgrade) + 1})'
            gates = [f'(or {pick} (and {upgraded} (research-completed {TECH[upgrade]})))']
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


def decision(*, scoring=None):
    """Pure production fragment, run after the target and clock checks."""
    text = ''.join(part.strip() + '\n' for part in (
        learned_route.render(), learned_scores.render() if scoring is None else scoring,
        select(), reorder()))
    return resolve_tech(text)


def resolve_tech(text):
    # The historical exporter used ri-crossbow, while the pinned Builder
    # defines ri-crossbowman. Resolve all three using verified numeric IDs.
    for name, number in TECH.items():
        text = text.replace(learned_facts.TECHS[name] + ')', str(number) + ')')
    if 'ri-' in text:
        raise ValueError('unresolved technology alias')
    return text


SAVED = 12026


def block(resume, *, scoring=None):
    """Use the native strategic target, restoring the caller's temporary target."""
    back = f'(up-jump-direct c: {resume})'
    # AB-Core's castle siting code uses SN 249 as a scratch slot. SN 363
    # holds the strategic opponent. Do not interpret a temporary target as
    # the enemy, and do not rewrite the native choice in 363.
    save = f'(up-modify-goal {SAVED} s:= sn-target-player)'
    restore = f'(up-modify-sn sn-target-player g:= {SAVED})'
    parts = [
        rule(['(true)'], [f'(up-get-fact 0 0 {NOW})']),
        rule([f'(or (up-compare-goal {NOW} g:< {NEXT}) '
              '(or (current-age < castle-age) (town-under-attack)))'], [back]),
        rule(['(or (up-compare-sn 363 c:< 1) (up-compare-sn 363 c:> 8))'], [back]),
        rule(['(true)'], [save, '(up-modify-sn sn-target-player s:= 363)']),
        rule(['(not (and (player-in-game target-player) '
              '(and (stance-toward target-player enemy) (players-stance target-player enemy))))'],
             [restore, back]),
        rule(['(true)'], [copy(NEXT, NOW), f'(up-modify-goal {NEXT} c:+ {PERIOD})']),
        decision(scoring=scoring), rule(['(true)'], [restore, back])]
    return ''.join(parts)

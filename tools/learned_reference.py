"""Generator-free reference for promoting a learned recommendation in a native production queue.

rows are slots 0..15 as (native line ID, native gap, weighted gap); slot 15 is the top.
A negative weighted gap forbids moving that row. Only an existing, consistent line is promoted
by swapping two complete rows; nothing is inserted and nothing is researched.
"""

KNIGHT, SPEARMAN, ARCHER, SKIRMISHER = 38, 93, 4, 7
CONTROLLED = frozenset((KNIGHT, SPEARMAN, ARCHER, SKIRMISHER))
SLOTS = 16
TOP = SLOTS - 1
# action -> (line ID, upgrade name, whether that upgrade must already be researched)
ACTIONS = {
    'knight': (KNIGHT, None, False),
    'spearman': (SPEARMAN, 'pikeman', False),
    'pikeman': (SPEARMAN, 'pikeman', True),
    'archer': (ARCHER, 'crossbowman', False),
    'crossbowman': (ARCHER, 'crossbowman', True),
    'skirmisher': (SKIRMISHER, 'elite_skirmisher', False),
    'elite_skirmisher': (SKIRMISHER, 'elite_skirmisher', True),
}


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _check(rows, recommendation, researched, trainable, ready):
    if not isinstance(rows, list) or len(rows) != SLOTS:
        raise ValueError(f'rows must be a list of {SLOTS} records')
    for row in rows:
        if not isinstance(row, tuple) or len(row) != 3 or not all(map(_is_int, row)):
            raise ValueError(f'bad row {row!r}')
    if not isinstance(recommendation, str):
        raise ValueError('recommendation must be a string')
    if not isinstance(researched, (set, frozenset)) or not all(isinstance(x, str) for x in researched):
        raise ValueError('researched must be a set of action names')
    for name, ids in (('trainable', trainable), ('ready', ready)):
        if not isinstance(ids, (set, frozenset)) or not all(map(_is_int, ids)):
            raise ValueError(f'{name} must be a set of line IDs')


def choose_slot(rows, recommendation, researched, trainable, ready):
    """Index (14..0) to swap with slot 15, or None to keep the original order."""
    _check(rows, recommendation, researched, trainable, ready)
    if recommendation not in ACTIONS:  # wait and unknown actions
        return None
    line, upgrade, needed = ACTIONS[recommendation]
    if upgrade is not None and (upgrade in researched) != needed:
        return None
    usable = lambda r: r[2] >= 0 and r[0] in trainable and r[0] in ready
    top = rows[TOP]
    if top[0] not in CONTROLLED or not usable(top) or top[0] == line:
        return None
    for i in range(TOP - 1, -1, -1):
        if rows[i][0] == line and usable(rows[i]):
            return i
    return None


def apply_order(rows, recommendation, researched, trainable, ready):
    """New list with the chosen record and slot 15 swapped; the input is never modified."""
    i = choose_slot(rows, recommendation, researched, trainable, ready)
    out = list(rows)
    if i is not None:
        out[i], out[TOP] = out[TOP], out[i]
    return out

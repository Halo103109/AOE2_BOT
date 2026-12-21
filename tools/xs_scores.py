"""Emit three frozen linear actors without XS file access, floats or globals."""
from tools import learned_scores, xs_collect as abi

MODE_FUNCS = {'general': 'abGeneral', 'crowd': 'abCrowd', 'lines': 'abLines'}


def _mode(mode, actor, goals):
    features, index, weights = actor
    slots = learned_scores.SLOTS
    # XS Check rejects ten-digit integer literals. Reconstruct the exact
    # absent-action score -2**30 with two nine-digit operands.
    half = learned_scores.UNUSED_SCORE // 2
    lines = [f'void {MODE_FUNCS[mode]}() {{']
    for i, name in enumerate(slots):
        bias = weights[0][index[name]] if name in index else half
        lines.append(f'    int s{i} = {bias};')
    for i, name in enumerate(slots):
        if name not in index:
            lines.append(f'    s{i} = s{i} - {-half};')

    for feature, row in zip(features[1:], weights[1:], strict=True):
        updates = []
        for i, name in enumerate(slots):
            weight = row[index[name]] if name in index else 0
            if weight:
                sign = '+' if weight > 0 else '-'
                updates.append(f's{i} = s{i} {sign} {abs(weight)};')
        if updates:
            lines.append(f"    if (xsGetGoal({goals[feature]}) == 1) {{ {' '.join(updates)} }}")
    for i, goal in enumerate(slots.values()):
        lines.append(f'    xsSetGoal({goal}, s{i});')
    return '\n'.join([*lines, '}'])


def render():
    goals, actors = abi.schema()
    reset = [f'void {abi.RESET_CALL}() {{']
    reset.extend(f'    xsSetGoal({n}, 0);' for n in goals.values())
    reset.extend([f'    xsSetGoal({abi.RECEIPT_GOAL}, 1);', '}'])
    dispatch = [f'void {abi.SCORE_CALL}() {{', f'    if (xsGetGoal({abi.RECEIPT_GOAL}) == 1) {{']
    functions = ['\n'.join(reset)]
    for mode, number in learned_scores.MODES.items():
        functions.append(_mode(mode, actors[mode], goals))
        dispatch.extend([f'        if (xsGetGoal({abi.MODE_GOAL}) == {number}) {{',
                         f'            {MODE_FUNCS[mode]}();',
                         f'            xsSetGoal({abi.RECEIPT_GOAL}, 2);', '        }'])
    functions.append('\n'.join([*dispatch, '    }', '}']))
    source = '\n\n'.join(functions) + '\n'
    if not source.isascii() or max(map(len, source.splitlines())) > 200:
        raise ValueError('unrepresentable XS source')
    return source

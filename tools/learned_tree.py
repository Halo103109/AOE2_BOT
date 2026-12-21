"""Lower an audited compact decision table into jump-free AoE2 DE PER rules.

Standard library only (plus ``training.apprentice.compact``). Pure function:
no IO, no side effects, no mutation of inputs, no jumps, and no arbitrary
fallback action when no candidate in the matched leaf is legal.
"""
from __future__ import annotations

from training.apprentice import compact

__all__ = (
    'CODE_MAX',
    'CODE_MIN',
    'GOAL_MAX',
    'GOAL_MIN',
    'MAX_LINE_LENGTH',
    'MAX_RULES',
    'MAX_RULE_ELEMENTS',
    'THRESHOLD_MAX',
    'THRESHOLD_MIN',
    'compile_table',
)

GOAL_MIN = 1
GOAL_MAX = 15849
CODE_MIN = 1
CODE_MAX = 32767
THRESHOLD_MIN = -(2**31)
THRESHOLD_MAX = 2**31 - 1
MAX_RULE_ELEMENTS = 32
MAX_RULES = 10_000
MAX_LINE_LENGTH = 255


def _plain_int(value: object) -> bool:
    return type(value) is int


def _check_int_range(value: object, lo: int, hi: int, label: str) -> int:
    if not _plain_int(value):
        raise ValueError(f'{label} must be a plain int')
    if not (lo <= value <= hi):
        raise ValueError(f'{label} out of range [{lo}, {hi}]: {value}')
    return value


def _check_mapping(
    mapping: object,
    expected_keys: list[str],
    lo: int,
    hi: int,
    label: str,
) -> dict[str, int]:
    if not isinstance(mapping, dict):
        raise ValueError(f'{label} must be a dict')
    expected = set(expected_keys)
    keys = set(mapping.keys())
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected, key=repr)
        raise ValueError(
            f'{label} must exactly cover expected keys '
            f'(missing={missing!r}, extra={extra!r})'
        )
    checked: dict[str, int] = {}
    for name in expected_keys:
        checked[name] = _check_int_range(mapping[name], lo, hi, f'{label}[{name!r}]')
    return checked


def _format_rule(facts: list[str], actions: list[str]) -> list[str]:
    if not facts or not actions:
        raise ValueError('rule must have at least one fact and one action')
    elements = len(facts) + len(actions)
    if elements > MAX_RULE_ELEMENTS:
        raise ValueError(
            f'rule has {elements} elements, exceeding limit {MAX_RULE_ELEMENTS}'
        )
    lines = [
        '(defrule',
        *(f'    {clause}' for clause in facts),
        '    =>',
        *(f'    {clause}' for clause in actions),
        ')',
    ]
    for line in lines:
        if not line.isascii() or len(line) > MAX_LINE_LENGTH:
            raise ValueError('generated PER line exceeds ASCII or length limit')
    return lines


def compile_table(
    table,
    *,
    features: dict[str, int],
    legal: dict[str, int],
    codes: dict[str, int],
    gate: int,
    output: int,
) -> str:
    """Compile a verified compact decision table into jump-free PER defrules.

    The caller is responsible for resetting ``output`` to ``0`` before enabling
    ``gate = 1``. Emitted rules write ``output`` only when ``gate == 1``,
    ``output == 0``, a leaf's full branch path matches, and a candidate action's
    ``legal`` goal equals ``1`` (in leaf priority order). When no candidate in
    the matched leaf is legal, ``output`` stays ``0`` so base logic takes over.
    """
    compact.check(table)

    gate_id = _check_int_range(gate, GOAL_MIN, GOAL_MAX, 'gate')
    output_id = _check_int_range(output, GOAL_MIN, GOAL_MAX, 'output')

    table_features: list[str] = table['features']
    table_actions: list[str] = table['actions']

    feat_goals = _check_mapping(features, table_features, GOAL_MIN, GOAL_MAX, 'features')
    legal_goals = _check_mapping(legal, table_actions, GOAL_MIN, GOAL_MAX, 'legal')
    action_codes = _check_mapping(codes, table_actions, CODE_MIN, CODE_MAX, 'codes')

    used_goals: dict[int, str] = {}
    goal_entries = [
        ('gate', gate_id),
        ('output', output_id),
        *((f'features[{name!r}]', feat_goals[name]) for name in table_features),
        *((f'legal[{name!r}]', legal_goals[name]) for name in table_actions),
    ]
    for label, goal_id in goal_entries:
        if goal_id in used_goals:
            raise ValueError(
                f'goal conflict on {goal_id}: {used_goals[goal_id]} and {label}'
            )
        used_goals[goal_id] = label

    used_codes: dict[int, str] = {}
    for name in table_actions:
        code = action_codes[name]
        if code in used_codes:
            raise ValueError(
                f'action code conflict on {code}: {used_codes[code]!r} and {name!r}'
            )
        used_codes[code] = name

    total_rules = table['stats']['priority_entries']
    if total_rules > MAX_RULES:
        raise ValueError(
            f'table expands to {total_rules} rules, exceeding limit {MAX_RULES}'
        )

    nodes = table['nodes']
    feat_goal_by_id = [feat_goals[name] for name in table_features]
    legal_goal_by_id = [legal_goals[name] for name in table_actions]
    code_by_id = [action_codes[name] for name in table_actions]

    gate_fact = f'(goal {gate_id} 1)'
    output_fact = f'(goal {output_id} 0)'

    lines: list[str] = []
    rule_count = 0

    stack: list[tuple[int, tuple[str, ...]]] = [(0, ())]
    while stack:
        index, path = stack.pop()
        row = nodes[index]
        tag = row[0]
        if tag == compact.BRANCH:
            _, fid, threshold, left, right = row
            _check_int_range(threshold, THRESHOLD_MIN, THRESHOLD_MAX, 'threshold')
            f_goal = feat_goal_by_id[fid]
            stack.append((right, (*path, f'(up-compare-goal {f_goal} c:> {threshold})')))
            stack.append((left, (*path, f'(up-compare-goal {f_goal} c:<= {threshold})')))
        elif tag == compact.LEAF:
            for aid in row[1:]:
                facts = [gate_fact, output_fact, *path, f'(goal {legal_goal_by_id[aid]} 1)']
                actions = [f'(set-goal {output_id} {code_by_id[aid]})']
                lines.extend(_format_rule(facts, actions))
                rule_count += 1
                if rule_count > MAX_RULES:
                    raise ValueError(
                        f'rule count {rule_count} exceeds limit {MAX_RULES}'
                    )
        else:
            raise ValueError(f'unexpected node tag: {tag}')

    if rule_count == 0:
        raise ValueError('table emitted no rules')

    text = '\n'.join(lines) + '\n'
    if not text.isascii():
        raise ValueError('generated PER text must be ASCII')
    return text

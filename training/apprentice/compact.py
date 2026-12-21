"""Auditable pure-integer decision table compiled from an apprentice tree.

Purpose and scope
-----------------
``compile_tree`` converts a tree verified by ``training.apprentice.tree.check``
into a compact, weight-free, probability-free integer branch table for offline
auditing and equivalence checks.  All training weights, rational supports,
``min_leaf`` and ``groups`` metadata are stripped; only internal split logic
and ordered leaf action priorities remain.  This table is an offline inspection
artifact only: do not assume it is ready for live deployment, and do not treat
it as generated game code.  No dynamic code is constructed or executed.

Table format (JSON-serialisable dict)
-------------------------------------
  kind       'apprentice-compact-table'
  version    1 (plain int)
  topic      non-empty topic string from the source tree
  scope      fixed disclaimer that the table is for offline auditing only
  features   sorted list of distinct non-empty feature name strings (name dict)
  actions    sorted list of distinct non-empty action strings used in leaves
  max_nodes  positive plain int node budget enforced at compile and check time
  nodes      non-empty preorder list of pure-int rows (lists of plain ints):
               branch row: [0, feature_id, threshold, left_index, right_index]
               leaf row:   [1, action_id_0, action_id_1, ...]
             Every internal branch tests ``x[features[feature_id]] <= threshold``
             (left) vs ``> threshold`` (right).  Each leaf lists distinct action
             indices in descending priority order.
  stats      plain-int scale summary verified by ``check``:
               nodes, branches, leaves, depth, features, used_features,
               actions, priority_entries, max_leaf_candidates

Prediction equivalence
----------------------
``predict(table, x, legal)`` walks ``nodes`` from index 0 using integer
comparisons only, scans the reached leaf's action priority list for the first
action present in ``legal``, and falls back to ``legal[0]`` when none is legal.
Input validation and outputs match ``training.apprentice.tree.predict`` exactly.
"""
from . import tree

KIND = 'apprentice-compact-table'
VERSION = 1
SCOPE = ('auditable offline integer decision table only; '
         'not a deployable policy or generated game script')
DEFAULT_MAX_NODES = 127
BRANCH = 0
LEAF = 1
DEPTH_CAP = tree.DEPTH_CAP
RESERVED = tree.RESERVED
TABLE_KEYS = frozenset((
    'kind', 'version', 'topic', 'scope', 'features',
    'actions', 'max_nodes', 'nodes', 'stats',
))
_CHECKED = {}  # repr of recently checked tables; repr keeps int/bool/float and list/tuple apart


def _text(v):
    return isinstance(v, str) and v != ''


def _int(v):
    return type(v) is int


def _need(ok, why):
    if not ok:
        raise ValueError(why)


def _features(x, features):
    _need(isinstance(x, dict) and x and all(_text(k) and _int(v) for k, v in x.items()),
          'x must map feature names to plain ints')
    _need(not RESERVED & x.keys(), 'reserved feature name')
    _need(x.keys() == set(features), 'feature set differs within the topic')


def _legal(legal):
    _need(isinstance(legal, list) and legal and all(map(_text, legal))
          and len(set(legal)) == len(legal), 'legal must list distinct action strings')


def _walk(nodes, n_features, n_actions):
    def need(ok):
        _need(ok, 'malformed table')

    branches = leaves = max_depth = priority_entries = max_leaf_candidates = 0
    used_features = set()
    used_actions = set()
    cursor = 0
    stack = [(0, 0)]  # (expected_index, level)

    while stack:
        expected, level = stack.pop()
        need(cursor == expected and cursor < len(nodes) and level <= DEPTH_CAP)
        row = nodes[cursor]
        cursor += 1
        need(isinstance(row, list) and row and all(_int(v) for v in row))
        if level > max_depth:
            max_depth = level
        tag = row[0]
        if tag == LEAF:
            cands = row[1:]
            need(bool(cands) and all(0 <= a < n_actions for a in cands)
                 and len(set(cands)) == len(cands))
            leaves += 1
            priority_entries += len(cands)
            if len(cands) > max_leaf_candidates:
                max_leaf_candidates = len(cands)
            used_actions.update(cands)
        elif tag == BRANCH:
            need(len(row) == 5 and level < DEPTH_CAP)
            _, fid, _threshold, left, right = row
            need(0 <= fid < n_features and 0 <= left < len(nodes) and 0 <= right < len(nodes))
            branches += 1
            used_features.add(fid)
            stack.append((right, level + 1))
            stack.append((left, level + 1))
        else:
            need(False)

    need(cursor == len(nodes))
    need(len(used_actions) == n_actions)
    return {
        'nodes': len(nodes),
        'branches': branches,
        'leaves': leaves,
        'depth': max_depth,
        'features': n_features,
        'used_features': len(used_features),
        'actions': n_actions,
        'priority_entries': priority_entries,
        'max_leaf_candidates': max_leaf_candidates,
    }


def check(table):
    """Raise ValueError unless table is a well-formed integer decision table; return it."""
    def need(ok):
        _need(ok, 'malformed table')

    need(isinstance(table, dict) and table.keys() == TABLE_KEYS)
    need(isinstance(table['kind'], str) and table['kind'] == KIND
         and _int(table['version']) and table['version'] == VERSION
         and _text(table['topic'])
         and isinstance(table['scope'], str) and table['scope'] == SCOPE)
    features, actions = table['features'], table['actions']
    need(isinstance(features, list) and features and all(map(_text, features))
         and features == sorted(set(features)) and not RESERVED & set(features))
    need(isinstance(actions, list) and actions and all(map(_text, actions))
         and actions == sorted(set(actions)))
    max_nodes, nodes = table['max_nodes'], table['nodes']
    need(_int(max_nodes) and max_nodes >= 1)
    need(isinstance(nodes, list) and 1 <= len(nodes) <= max_nodes
         and len(nodes) < 2 ** (DEPTH_CAP + 1))
    expected_stats = _walk(nodes, len(features), len(actions))
    stats = table['stats']
    need(isinstance(stats, dict) and stats.keys() == expected_stats.keys()
         and all(_int(v) for v in stats.values()) and stats == expected_stats)
    return table


def compile_tree(model, *, max_nodes=DEFAULT_MAX_NODES):
    """Compile a verified apprentice tree into a bounded integer decision table."""
    _need(_int(max_nodes) and max_nodes >= 1, 'invalid node budget')
    tree.check(model)
    src = model['nodes']
    _need(len(src) <= max_nodes,
          f'tree has {len(src)} nodes, exceeding max_nodes={max_nodes}')
    features = list(model['features'])
    f_index = {name: i for i, name in enumerate(features)}
    actions = sorted({a for n in src if 'support' in n for a, _ in n['support']})
    a_index = {name: i for i, name in enumerate(actions)}
    nodes = [
        [LEAF, *(a_index[a] for a, _ in n['support'])]
        if 'support' in n else
        [BRANCH, f_index[n['feature']], n['threshold'], n['left'], n['right']]
        for n in src
    ]
    stats = _walk(nodes, len(features), len(actions))
    table = {
        'kind': KIND,
        'version': VERSION,
        'topic': model['topic'],
        'scope': SCOPE,
        'features': features,
        'actions': actions,
        'max_nodes': max_nodes,
        'nodes': nodes,
        'stats': stats,
    }
    return check(table)


def predict(table, x, legal):
    """Return the highest-priority legal action at x's leaf, else legal[0]."""
    _need(isinstance(table, dict), 'malformed table')
    key = repr(table)
    if key not in _CHECKED:
        check(table)
        if len(_CHECKED) >= 16:
            _CHECKED.pop(next(iter(_CHECKED)))
        _CHECKED[key] = True
    features = table['features']
    _features(x, features)
    _legal(legal)
    nodes, actions, i = table['nodes'], table['actions'], 0
    while nodes[i][0] == BRANCH:
        _, fid, threshold, left, right = nodes[i]
        i = left if x[features[fid]] <= threshold else right
    allowed = set(legal)
    for aid in nodes[i][1:]:
        action = actions[aid]
        if action in allowed:
            return action
    return legal[0]

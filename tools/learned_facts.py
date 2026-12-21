"""Map frozen production-policy observations to native PER conditions.

``predicate(feature)`` takes one non-bias feature string from
experiments/lines-v1/policy.json, campaign-v3/policy.json or crowd-v1/policy.json
and returns PER fact clauses, each already wrapped in parentheses. Placed in one
``defrule``, the clauses together are true exactly when that feature would be 1.
This module only builds strings: it reads no files and touches no game, goal
or strategic number.

The semantics reuse the 0.5.6 seven-unit compiler (``tools.field.tests_for``,
which falls back to ``tools.per_program.predicate`` for the v3 inputs):

* ``food|wood|gold>=N``: ``(food-amount >= N)``. Training compares the floored
  stockpile, and the engine reports whole units.
* ``own_<unit>>=N``: ``(unit-type-count <id> >= N)`` with that unit's exact
  numeric ID. Training counts living troops of that exact unit, so upgraded and
  base units stay separate.
* ``seen_<unit>>=N``: ``(players-unit-type-count target-player <id> >= N)``.
  The target stays as the caller set it. Unlike 0.5.6, no condition on the
  TARGET goal is added; the caller guarantees a valid target.
* ``ready_<unit>>=1``: ``(research-completed <tech>)``. This means already
  researched, not affordable or researchable now.
* ``complete_<building>>=1``: at least one finished building of that type.
* ``foundation_<building>>=1``: none finished and at least one placed. Training
  treats this as the opposite of ``complete`` (still under construction), so a
  finished building makes it false even if another foundation exists.
* ``available_<unit>>=1``: this action is legal now. For knight it means the unit
  can be trained. For a base unit it means its line's upgrade is not researched
  and the base unit can be trained. For an upgraded unit, the training action
  either researches the upgrade (not yet researched) or trains the unit
  (researched). 0.5.6 emitted these two guarded branches as separate rules.
  Here they are joined as the binary ``(or (and A B) (and C D))`` form that
  ``tools.teacher_flow`` parses. ``branches()`` returns the same
  mutually exclusive branches one by one, for callers limited to the
  ``tools.per_vm`` subset, which has no logical combinators.

Assumptions:
1. The unit IDs and technology names are the ones in ``tools.per_program.UNITS``
   and ``TECHS`` and ``tools.field.BASE``, which the repository has already
   checked with ``tools.per_vm``.
2. ``can-train`` and ``can-research`` stand for the simulator's legal mask (idle
   building, open building, enabled for the civilization, affordable), as in
   0.5.6. The engine's own extra checks, such as population room, are accepted
   as they are.
3. The engine supports binary ``and``/``or`` in rule facts. Only the three
   upgraded ``available_`` features use them.
4. Feature strings must match exactly. Anything else is rejected, so caller
   text never reaches the output.
"""

__all__ = ('UNITS', 'TECHS', 'FEATURES', 'predicate', 'branches')

_UNIT_IDS = (('knight', 38), ('pikeman', 358), ('crossbowman', 24), ('elite_skirmisher', 6),
             ('spearman', 93), ('archer', 4), ('skirmisher', 7))
_TECH_NAMES = (('pikeman', 'ri-pikeman'), ('crossbowman', 'ri-crossbow'),
               ('elite_skirmisher', 'ri-elite-skirmisher'))
# Base unit -> upgraded unit of the same line (training.lines NAMES[4:] / NAMES[1:4]).
_LINE = (('spearman', 'pikeman'), ('archer', 'crossbowman'), ('skirmisher', 'elite_skirmisher'))
_BUILDINGS = ('barracks', 'archery-range', 'stable')
_RESOURCES = (('food', (60, 100, 160, 210, 300)), ('wood', (35, 60, 120, 230, 350)),
              ('gold', (45, 75, 90, 130, 165, 220)))
_COUNTS = (1, 3, 6)

UNITS: dict[str, int] = dict(_UNIT_IDS)
TECHS: dict[str, str] = dict(_TECH_NAMES)

_ID = dict(_UNIT_IDS)
_TECH = dict(_TECH_NAMES)
_UPGRADE_OF = dict(_LINE)
_V3 = tuple(name for name, _ in _UNIT_IDS[:4])
_BASE = tuple(name for name, _ in _UNIT_IDS[4:])


def _cuts():
    """Same order as training.lines.CUTS; the v3 inputs are its prefix."""
    cuts = [(name, cut) for name, values in _RESOURCES for cut in values]
    cuts += [(kind+'_'+unit, n) for kind in ('own', 'seen') for unit in _V3 for n in _COUNTS]
    cuts += [('ready_'+unit, 1) for unit in _V3[1:]]
    cuts += [(kind+'_'+unit, n) for kind in ('own', 'seen') for unit in _BASE for n in _COUNTS]
    cuts += [(kind+'_'+b, 1) for kind in ('complete', 'foundation') for b in _BUILDINGS]
    cuts += [('available_'+unit, 1) for unit, _ in _UNIT_IDS]
    return tuple(cuts)


_CUTS = _cuts()
FEATURES: tuple[str, ...] = tuple(f'{key}>={n}' for key, n in _CUTS)
_PARSED = dict(zip(FEATURES, _CUTS))


def _parse(feature):
    if type(feature) is not str:
        raise TypeError('feature must be a str')
    try:
        return _PARSED[feature]
    except KeyError:
        raise ValueError('not a frozen policy feature') from None


def _available(unit):
    """0.5.6 choices(): mutually exclusive branches, each a conjunction."""
    if unit in _TECH:
        done = f'(research-completed {_TECH[unit]})'
        return ((f'(not {done})', f'(can-research {_TECH[unit]})'),
                (done, f'(can-train {_ID[unit]})'))
    if unit in _UPGRADE_OF:
        return ((f'(not (research-completed {_TECH[_UPGRADE_OF[unit]]}))', f'(can-train {_ID[unit]})'),)
    return ((f'(can-train {_ID[unit]})',),)


def branches(feature: str) -> tuple[tuple[str, ...], ...]:
    """Alternatives that are never true together; the feature holds iff exactly one holds.

    Every feature has one branch except the upgraded units' ``available_``,
    which have two (research the upgrade, or train after it).
    """
    key, n = _parse(feature)
    if key in ('food', 'wood', 'gold'):
        return ((f'({key}-amount >= {n})',),)
    kind, _, label = key.partition('_')
    if kind == 'own':
        return ((f'(unit-type-count {_ID[label]} >= {n})',),)
    if kind == 'seen':
        return ((f'(players-unit-type-count target-player {_ID[label]} >= {n})',),)
    if kind == 'ready':
        return ((f'(research-completed {_TECH[label]})',),)
    if kind == 'complete':
        return ((f'(building-type-count {label} >= 1)',),)
    if kind == 'foundation':
        return ((f'(building-type-count {label} < 1)', f'(building-type-count-total {label} >= 1)'),)
    if kind == 'available':
        return _available(label)
    raise AssertionError('unmapped feature')  # unreachable: _PARSED is closed


def predicate(feature: str) -> tuple[str, ...]:
    """Clauses for one defrule; their conjunction holds iff the feature is 1."""
    options = branches(feature)
    if len(options) == 1:
        return options[0]
    (a, b), (c, d) = options
    return (f'(or (and {a} {b}) (and {c} {d}))',)

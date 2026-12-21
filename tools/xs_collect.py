"""PER observation bank and two guarded calls shared by the three PPO policies."""
from tools import learned_actor, learned_facts, learned_priority, learned_scores

MODE_GOAL = learned_scores.MODE_GOAL
RECEIPT_GOAL = 12027
FEATURE_BASE = 12100
RESET_CALL, SCORE_CALL = 'abPpoReset', 'abPpoScore'


def schema():
    """Keep each feature's original index, even if its entire row is zero."""
    inputs = learned_facts.FEATURES
    if len(inputs) > 100 or len(set(inputs)) != len(inputs):
        raise ValueError('invalid feature bank')
    if tuple(learned_scores.SLOTS.items()) != tuple(zip(learned_priority.ACTIONS, range(12010, 12018))):
        raise ValueError('unexpected output layout')
    actors, used = {}, set()
    for mode in learned_scores.MODES:
        actor = learned_actor.load_actor(mode)
        # Same order and integer safety checks as the frozen PER exporter.
        features, index, weights = learned_scores._validate_actor(mode, actor)
        if not set(features[1:]).issubset(inputs):
            raise ValueError('unknown feature')
        used.update(f for f, row in zip(features[1:], weights[1:], strict=True) if any(row))
        actors[mode] = (features, index, weights)
    goals = {name: FEATURE_BASE + i for i, name in enumerate(inputs) if name in used}
    return goals, actors


def active_features():
    return tuple((goal, name) for name, goal in schema()[0].items())


def render():
    rule = learned_scores._format_rule
    ready = f'(goal {RECEIPT_GOAL} 1)'
    rules = [rule(['(true)'], [f'(set-goal {RECEIPT_GOAL} 0)', f'(xs-script-call "{RESET_CALL}")'])]
    for goal, name in active_features():
        clauses = [learned_scores._validate_clause(c) for c in learned_facts.predicate(name)]
        rules.append(rule([ready, *clauses], [f'(set-goal {goal} 1)']))
    rules.append(rule([ready], [f'(xs-script-call "{SCORE_CALL}")']))
    # Clearing MODE suppresses all selections, even if the score bank was only
    # partially updated. The caller restores the original enemy and queue.
    rules.append(rule([f'(not (goal {RECEIPT_GOAL} 2))'], [f'(set-goal {MODE_GOAL} 0)']))
    return learned_priority.resolve_tech('\n\n'.join(rules) + '\n')

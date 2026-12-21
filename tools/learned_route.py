"""Pick the production strategy mode from the live diplomacy of all eight seats.

Goal 12000 receives general=1, crowd=2, lines=3, or 0 when no mutual enemy is in
game. Goals 12001..12003 count other seats, mutual enemies and mutual allies.
The caller gates the result by age or current goal and owns every other goal.
"""
MODE, OTHERS, FOES, ALLIES = range(12000, 12004)
MODES = {'general': 1, 'crowd': 2, 'lines': 3}


def classify(others: int, foes: int, allies: int) -> str | None:
    counts = (others, foes, allies)
    if any(type(n) is not int or not 0 <= n <= 7 for n in counts) or foes+allies > others:
        raise ValueError('invalid seat counts')
    if not foes:
        return None
    if (others, foes, allies) in ((1, 1, 0), (3, 2, 1)):
        return 'lines'
    return 'crowd' if others >= 4 and foes == others else 'general'


def rule(facts, actions):
    return '\n'.join(['(defrule', *('  '+p for p in [*facts, '=>', *actions]), ')'])


def add(goal):
    return f'(up-modify-goal {goal} c:+ 1)'


def mode(value):
    return f'(set-goal {MODE} {value})'


def render() -> str:
    rules = [rule(['(true)'], [f'(set-goal {g} 0)' for g in (MODE, OTHERS, FOES, ALLIES)])]
    for n in range(1, 9):
        seat = [f'(player-in-game {n})', f'(not (player-number {n}))']
        rules.append(rule(seat, [add(OTHERS)]))
        for goal, stance in ((FOES, 'enemy'), (ALLIES, 'ally')):
            mutual = [f'(stance-toward {n} {stance})', f'(players-stance {n} {stance})']
            rules.append(rule(seat+mutual, [add(goal)]))
    rules += [
        rule([f'(up-compare-goal {FOES} c:>= 1)'], [mode(MODES['general'])]),
        rule([f'(goal {OTHERS} 1)', f'(goal {FOES} 1)'], [mode(MODES['lines'])]),
        rule([f'(goal {OTHERS} 3)', f'(goal {FOES} 2)', f'(goal {ALLIES} 1)'],
             [mode(MODES['lines'])]),
        rule([f'(up-compare-goal {OTHERS} c:>= 4)', f'(up-compare-goal {FOES} g:== {OTHERS})'],
             [mode(MODES['crowd'])]),
    ]
    return '\n'.join(rules)+'\n'


if __name__ == '__main__':
    print(render(), end='')

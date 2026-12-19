"""Ordinary land-start economy and an engine-managed army for the offline candidate."""
from tools.per_program import (AGE, ATTACK_TIME, CLOCK, DUE, FARM_TIME, HOUSE_COUNT,
                               TARGET, schedule, sn)

OPENING = {
    'enable-new-building-system': 1, 'cap-civilian-builders': 7,
    'cap-civilian-gatherers': -1, 'livestock-to-town-center': 1,
    'minimum-civilian-explorers': 0, 'cap-civilian-explorers': 0,
    'total-number-explorers': 1, 'number-explore-groups': 1,
    'minimum-explore-group-size': 1, 'maximum-explore-group-size': 1,
    'enable-boar-hunting': 1, 'minimum-boar-hunt-group-size': 6,
    'maximum-hunt-drop-distance': 18,
    'enable-training-queue': 0, 'enable-research-queue': 0,
    'maximum-attack-group-size': 36, 'minimum-attack-group-size': 4,
    'number-attack-groups': 1, 'percent-attack-soldiers': 72,
    'number-defend-groups': 1,
}

# Use the native scheduler. Cap farms by the workforce to leave wood for production.
GATHER = (
    (['(current-age == dark-age)', '(unit-type-count villager < 14)'], (72, 28, 0, 0)),
    (['(current-age == dark-age)', '(unit-type-count villager >= 14)'], (57, 30, 13, 0)),
    (['(current-age == feudal-age)'], (53, 28, 19, 0)),
    ([AGE], (42, 30, 26, 2)),
)
FARMS = ((7, 3), (12, 6), (18, 9), (25, 13), (34, 17), (47, 22), (60, 29), (79, 36))


def allocation(shares):
    if sum(shares) != 100 or min(shares) < 0:
        raise ValueError('gatherer shares must sum to 100')
    return [sn(resource+'-gatherer-percentage', pct) for resource, pct in
            zip(('food', 'wood', 'gold', 'stone'), shares)]


def economy(program, plan=None):
    program.section('Opening, exploration and gatherers')
    program.rule(['(true)'], [sn(k, v) for k, v in OPENING.items()]+['(disable-self)'])
    for tests, shares in GATHER:
        program.rule([DUE]+tests, allocation(shares))
    program.rule([DUE, AGE, '(gold-amount < 75)', '(food-amount >= 250)'],
                 allocation((32, 29, 37, 2)))
    program.rule([DUE, AGE, '(wood-amount < 95)'], allocation((37, 41, 20, 2)))
    program.rule([DUE, AGE, '(food-amount < 100)', '(wood-amount >= 140)'],
                 allocation((53, 26, 19, 2)))
    if plan is not None:
        plan.early(program)

    program.section('Guard foundations. Fact 28 counts completed buildings.')
    program.rule(['(true)'], [f'(up-get-fact 28 house {HOUSE_COUNT})'])
    program.rule(['(population-headroom > 0)', '(housing-headroom < 5)',
                  f'(building-type-count-total house g:<= {HOUSE_COUNT})', '(can-build house)'],
                 ['(build house)'])

    def build(name, workers, extra=(), count=1):
        program.rule([f'(unit-type-count villager >= {workers})', *extra,
                      f'(building-type-count-total {name} < {count})', f'(can-build {name})'],
                     [f'(build {name})'])

    build('town-center', 1)
    build('lumber-camp', 5)
    build('mill', 7)
    build('mining-camp', 13)
    build('barracks', 16)
    feudal = ['(current-age >= feudal-age)']
    if plan is not None and 'B' in plan.code:
        plan.feudal(build)
    else:
        build('blacksmith', 12, feudal)
        build('market', 12, feudal)
        build('archery-range', 16, feudal)
        build('stable', 16, feudal)
    build('siege-workshop', 38, [AGE, '(wood-amount >= 350)'])
    build('monastery', 44, [AGE, '(wood-amount >= 350)'])
    build('town-center', 48, [AGE, '(wood-amount >= 500)'], 2)

    program.section('Farming, aging and villagers')
    for workers, cap in FARMS:
        program.rule([f'(up-compare-goal {CLOCK} g:>= {FARM_TIME})',
                      f'(unit-type-count villager >= {workers})',
                      f'(building-type-count-total farm < {cap})', '(housing-headroom > 1)',
                      *(plan.farm() if plan else []), '(wood-amount >= 85)', '(can-build farm)'],
                     ['(build farm)']+schedule(FARM_TIME, 10))
    for goal, conditions in (
            ('ri-loom', ['(unit-type-count villager >= 17)']),
            ('feudal-age', ['(current-age == dark-age)']),
            ('castle-age', ['(current-age == feudal-age)']),
            ('imperial-age', ['(current-age == castle-age)', '(unit-type-count villager >= 55)'])):
        program.rule(conditions+[f'(can-research {goal})'],
                     [f'(research {goal})']+(plan.after(goal) if plan else []))
    for age, limit, reserve in [('== dark-age', 22, 0), ('== feudal-age', 29, 0),
                                ('>= castle-age', 36, 0), ('>= castle-age', 95, 15)]:
        program.rule([f'(current-age {age})', f'(unit-type-count-total villager < {limit})',
                      f'(population-headroom > {reserve})', '(can-train villager)'],
                     ['(train villager)'])
    for tech in ('ri-double-bit-axe', 'ri-horse-collar'):
        program.rule(['(current-age >= feudal-age)', '(wood-amount >= 160)',
                      '(food-amount >= 230)', *(plan.tech() if plan else []),
                      f'(can-research {tech})'], [f'(research {tech})'])
    program.rule(['(current-age == feudal-age)', '(town-under-attack)',
                  '(unit-type-count-total spearman < 5)', '(can-train spearman)'],
                 ['(train spearman)'])


def late_economy(program):
    program.section('Spend surplus after the production decision')
    for tech in ('ri-bow-saw', 'ri-wheel-barrow', 'ri-fletching', 'ri-bodkin-arrow',
                 'ri-bloodlines', 'ri-forging'):
        program.rule([DUE, AGE, '(food-amount >= 450)', '(wood-amount >= 180)',
                      '(gold-amount >= 180)', f'(can-research {tech})'], [f'(research {tech})'])
    program.rule([DUE, AGE, '(wood-amount >= 350)', '(gold-amount >= 225)',
                  '(military-population >= 11)', '(unit-type-count-total battering-ram < 3)',
                  '(can-train battering-ram)'], ['(train battering-ram)'])


def launch(program):
    program.section('Native attack groups, with a reserve at home')
    program.rule([DUE, AGE, f'(up-compare-goal {CLOCK} g:>= {ATTACK_TIME})',
                  f'(up-compare-goal {TARGET} c:> 0)', '(player-in-game target-player)',
                  '(stance-toward target-player enemy)', '(military-population >= 8)',
                  '(not (town-under-attack))'], ['(attack-now)'] + schedule(ATTACK_TIME, 75))

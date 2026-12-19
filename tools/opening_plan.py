"""Three independent early-game interventions. All expire before late production."""
from dataclasses import dataclass

from tools.per_economy import allocation
from tools.per_program import AGE, CLOCK, DUE, schedule, setg

CLICKED, RELAX, FEUDAL_END, OTHER = 182, 183, 184, 185
BEFORE = f'(goal {CLICKED} 0)'
DARK = '(current-age == dark-age)'
FEUDAL = '(current-age == feudal-age)'


@dataclass(frozen=True)
class Plan:
    code: str

    def __post_init__(self):
        if not self.code or ''.join(sorted(set(self.code))) != self.code or set(self.code)-set('BFW'):
            raise ValueError('use a sorted, non-empty subset of BFW')

    def early(self, program):
        program.section('Opening '+self.code+'. Release all restrictions on requesting Castle Age.')
        program.rule([AGE], [setg(CLICKED, 1)])
        if 'W' in self.code:
            shares = [
                ([DARK, '(unit-type-count villager < 14)'], (76, 24, 0, 0)),
                ([DARK, '(unit-type-count villager >= 14)'], (61, 33, 6, 0)),
                ([DARK, '(unit-type-count villager >= 20)'], (54, 37, 9, 0)),
                ([FEUDAL], (52, 36, 12, 0)), ([FEUDAL, '(gold-amount >= 230)'], (51, 44, 5, 0))]
            for checks, amounts in shares:
                program.rule([DUE, BEFORE, *checks], allocation(amounts))
        if 'B' in self.code:
            program.rule([FEUDAL, f'(goal {FEUDAL_END} 0)'], schedule(FEUDAL_END, 120))
            program.rule([FEUDAL, f'(up-compare-goal {CLOCK} g:>= {FEUDAL_END})'], [setg(OTHER, 1)])
            program.rule([f'(goal {CLICKED} 1)'], [setg(OTHER, 1)])
        if 'F' in self.code:
            program.rule(['(true)'], [setg(RELAX, 0)])
            for facts in ([DARK, '(building-type-count-total farm < 3)'],
                          [FEUDAL, '(building-type-count-total farm < 7)'],
                          ['(food-amount < 135)', '(unit-type-count villager >= 16)'],
                          [f'(up-compare-goal {CLOCK} c:>= 825)'], [f'(goal {CLICKED} 1)']):
                program.rule(facts, [setg(RELAX, 1)])

    def feudal(self, build):
        build('blacksmith', 12, [FEUDAL_OR_LATER])
        build('stable', 16, [FEUDAL_OR_LATER])
        build('archery-range', 16, [FEUDAL_OR_LATER, f'(goal {OTHER} 1)'])
        build('market', 12, [FEUDAL_OR_LATER, f'(goal {OTHER} 1)'])

    def farm(self):
        return [f'(goal {RELAX} 1)'] if 'F' in self.code else []

    def tech(self):
        return [f'(goal {CLICKED} 1)'] if 'F' in self.code else []

    def after(self, name):
        return [setg(CLICKED, 1)] if name == 'castle-age' else []


FEUDAL_OR_LATER = '(current-age >= feudal-age)'

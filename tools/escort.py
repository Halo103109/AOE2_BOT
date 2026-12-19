"""Isolated PER ablations for the choice of a pledged relief detachment."""
from tools.per_program import SLOTS, increment, setg
from tools.relations import WANT, hostile, isg

HOSTILES, MOUNTED = 189, 190


def always(program, task):
    return [isg(WANT, 2)]


def reported(program, task):
    # Recount now. An urgent order can fall between two diplomatic censuses.
    helping = [*task, isg(WANT, 2)]
    program.rule(helping, [setg(HOSTILES, 0), setg(MOUNTED, 0)])
    for seat in SLOTS:
        here = [*helping, *hostile(seat)]
        program.rule(here, [increment(HOSTILES)])
        program.rule([*here, f'(players-unit-type-count {seat} 38 >= 3)',
                      f'(players-unit-type-count {seat} 24 < 3)'], [setg(MOUNTED, 1)])
    return [isg(WANT, 2), isg(HOSTILES, 1), isg(MOUNTED, 1)]


VARIANTS = {'original': None, 'pikes': always, 'reported': reported}

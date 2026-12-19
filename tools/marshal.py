"""A bounded regrouping decision for Saladin without allies. Preserve every other script."""
from dataclasses import replace

from tools.field import ALLIES
from tools.generals import ENEMY, READY, SALADIN, Tactics
from tools.package_roster import FOLDER, NAME as BASE, OUT, edition, read
from tools.per_program import DUE, TARGET, schedule, setg
from tools.relations import BUSY, COVERED, SENT, WANT, compare, copy, isg, live, test
from tools.roster import PLAY
from training.series_check import save

NAME = 'AOE2_BOT-Commanders-054'
PACKING = FOLDER/'package-054.json'
MUSTER_FOE, MUSTER_END, CONSIDER, HOLD = range(384, 388)


def pause(program, *, guarded=True):
    program.section('Alone and short of troops. Delay a guarded raid or a blind attack only once.')
    program.rule([DUE], [setg(CONSIDER, 0), setg(HOLD, 0)])
    for reset in (compare(TARGET, '!=', MUSTER_FOE), test(ALLIES, '>', 0)):
        program.rule([DUE, test(MUSTER_FOE, '>', 0), reset], [setg(MUSTER_FOE, 0), setg(MUSTER_END, 0)])
    limited = [*READY, *ENEMY, isg(ALLIES, 0), isg(BUSY, 0), '(military-population < 12)']
    if guarded:
        program.rule([*limited, isg(COVERED, 1), isg(WANT, 1)], [setg(CONSIDER, 1)])
    program.rule([*limited, isg(COVERED, 0), isg(WANT, 0), '(military-population >= 8)'],
                 [setg(CONSIDER, 1)])
    wait = [DUE, isg(CONSIDER, 1)]
    program.rule([*wait, isg(MUSTER_FOE, 0)], [copy(MUSTER_FOE, TARGET), *schedule(MUSTER_END, 45)])
    program.rule([*wait, live(MUSTER_END)], [setg(HOLD, 1), setg(WANT, 0)])


def close(program):
    program.rule([DUE, test(SENT, '>', 0)], [setg(MUSTER_FOE, 0), setg(MUSTER_END, 0)])


GUARD = replace(SALADIN, tactics=Tactics(gate=(isg(HOLD, 0),), choose=pause, finish=close))
TEAM = tuple(GUARD if c == SALADIN else c for c in PLAY)
LOG = tuple(replace(c, name=c.name+'Log', probe=True) for c in TEAM)


def assemble(dest=OUT):
    return edition(dest, '0.5.4', NAME, (TEAM, LOG), BASE, ('AB-Saladin.per', 'AB-SaladinLog.per'))


def readers(dest=OUT):
    return read(dest, NAME, (TEAM, LOG))


if __name__ == '__main__':
    report = assemble()
    readers()
    save(PACKING, report)
    print(report['play']['archive_sha256'], report['probes']['archive_sha256'])

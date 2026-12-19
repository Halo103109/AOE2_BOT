"""Four more commanders using the same native economy, production and message transport."""
from dataclasses import replace

from tools.generals import CONTROL, KHAN, READY, SALADIN, Captain, Tactics
from tools.per_program import AGE, DUE, SLOTS, TARGET, schedule, setg
from tools.relations import (ALLY, HELP_POINT, HOME, MOVE, RAID, SENT, TO, WANT, WOOD, copy_xy,
                             expired, isg, live, test, valid)

RECOVERY, STAGE, LENGTH, SAME_ROUTE = range(191, 195)
WAYPOINT = 195  # 195 and 196 form a point. Per-opponent routes occupy 360 through 383.


def route(seat):
    if seat not in SLOTS:
        raise ValueError('invalid route owner')
    end = 360+3*(seat-1)
    return end, end+1


def assemble_army(program):
    program.section('Avoid a lone raid. Assemble the main army or respond to the ally.')
    program.rule([*READY, isg(WANT, 1)], [setg(WANT, 0)])


def regroup(program):
    program.section('Rebuild for a minute after danger. Help an ally if the town is safe again.')
    program.rule([AGE, '(town-under-attack)'], schedule(RECOVERY, 60))
    cautious = [*READY, live(RECOVERY)]
    program.rule(cautious, [setg(RAID, 0), setg(WANT, 0)])
    program.rule([*cautious, test(ALLY, '>', 0)], [setg(WANT, 2), *copy_xy(MOVE, HELP_POINT)])


def approach(program):
    program.section('Approach a distant worker via a currently visible point on the way.')
    program.rule([DUE], [setg(STAGE, 0), setg(LENGTH, -1)])
    raid = [*READY, isg(WANT, 1), *valid(HOME), *valid(WOOD)]
    program.rule(raid, [f'(up-get-point-distance {HOME} {WOOD} {LENGTH})'])
    far = [*raid, test(LENGTH, '>', 24)]
    program.rule(far, [*copy_xy(WAYPOINT, HOME), f'(up-lerp-tiles {WAYPOINT} {WOOD} c: 12)',
                       f'(up-bound-point {WAYPOINT} {WAYPOINT})'])
    program.rule([*far, *valid(WAYPOINT), f'(up-point-explored {WAYPOINT} == 15)'], [setg(STAGE, 1)])
    for seat in SLOTS:
        end, previous = route(seat)
        for invalid in (f'(not (player-in-game {seat}))', f'(not (stance-toward {seat} enemy))'):
            program.rule([live(end), invalid], [setg(end, 0)])
        compare = [DUE, isg(STAGE, 1), isg(TARGET, seat), live(end)]
        program.rule(compare, [f'(up-get-point-distance {WAYPOINT} {previous} {SAME_ROUTE})'])
        program.rule([*compare, test(SAME_ROUTE, '>=', 0), test(SAME_ROUTE, '<=', 4)], [setg(STAGE, 0)])
    program.rule([DUE, isg(STAGE, 1)], copy_xy(MOVE, WAYPOINT))


def remember_route(program):
    program.section('Record only the issued patrol. This never asserts arrival.')
    for seat in SLOTS:
        end, point = route(seat)
        sent = [DUE, isg(SENT, 1), isg(TO, seat)]
        program.rule([*sent, isg(STAGE, 1)], [*schedule(end, 180), *copy_xy(point, MOVE)])
        program.rule([*sent, isg(STAGE, 0)], [setg(end, 0)])


RICHARD = Captain(
    'AB-Richard', 3, 0, 6, 4, 4, 88,
    'Four minutes of protection. Call 232 and mark the ground.',
    'My banners will meet yours in battle.',
    'A company marches to your signal.',
    'My army chose battle. I failed our pledge.',
    tactics=Tactics((10, 10), choose=assemble_army))
SUN = Captain(
    'AB-SunTzu', 7, 7, 1, 2, 4, 61,
    'My scouts will watch for four minutes. Send 232 and a flare.',
    'I will watch your movements.',
    'A detachment is moving to your mark.',
    'I saw an opening and broke our agreement.',
    tactics=Tactics((18, 23)))
SUNDIATA = Captain(
    'AB-Sundiata', 6, 4, 4, 5, 5, 62,
    'We stand together for four minutes. Call 232 and mark your camp.',
    'Our alliance has ended. I remember who broke it.',
    'Our warriors are on their way to your camp.',
    'I failed our agreement. My warriors went elsewhere.',
    tactics=Tactics((11, 15), (expired(RECOVERY),), gratitude=3, choose=regroup))
PACHACUTI = Captain(
    'AB-Pachacuti', 6, 3, 5, 3, 5, 70,
    'I will secure the road for four minutes. Send 232 and a flare.',
    'I will remember why this road was closed.',
    'My company is on the road to your mark.',
    'My company took another road. I broke my pledge.',
    tactics=Tactics((10, 14), choose=approach, record=remember_route))

COMMANDERS = (KHAN, SALADIN, RICHARD, SUN, SUNDIATA, PACHACUTI)
PLAY = (*COMMANDERS, CONTROL)
LOGGERS = tuple(replace(c, name=c.name+'Log', probe=True) for c in PLAY)

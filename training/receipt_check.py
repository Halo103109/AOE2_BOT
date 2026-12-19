"""Exercise every 16-scan attack history and check that no other game rule changed."""
import json
import numpy as np

from tools.generals import ALARM, HANDLED, LOG7, RECALLED
from tools.package_receipt import FOLDER, NAME, PACKING, readers
from tools.package_roster import OUT, SHELF, bundles
from tools.package_sentry import readers as old
from tools.per_program import MODE, PULSE
from tools.per_vm import Machine
from training.per_eval import setup
from training.roster_check import REPORT as ORIGIN, ROOMS, integrity, random_decisions, room
from training.sentry_check import REPORT as PRIOR, roster_change
from training.series_check import save
from training.zip_driver import START

REPORT = FOLDER/'verification-057.json'


def unchanged(before, after):
    if HANDLED in before.goals:
        raise ValueError('goal already in use')
    flag = ('goal', str(HANDLED), '0')
    added = []
    reduced = []
    guards = 0
    for rule in after.rules:
        if any(x[:2] == ('set-goal', str(HANDLED)) for x in rule.orders):
            added.append(rule)
        else:
            if flag in rule.facts:
                if not any(x[0] == 'up-modify-goal' for x in rule.orders):
                    raise ValueError('guard is outside the timer')
                guards += 1
                rule = rule._replace(facts=tuple(x for x in rule.facts if x != flag))
            reduced.append(rule)
    if (guards != 1 or len(added) != 2 or reduced != before.rules
            or [list(x.orders) for x in added] != [[('set-goal', str(HANDLED), str(i))] for i in range(2)]):
        raise ValueError('change outside the two signal rules and one guard')


def pattern_set(width):
    return (np.arange(1 << width, dtype=np.uint32)[None, :] &
            (1 << np.arange(width, dtype=np.uint32)[:, None])) > 0


def cases(reader, spacing=1, block=4096, probe=False):
    """Exhaust every binary string. An alarm is owed only after a clear scan followed by a new attack."""
    if spacing not in (1, 3, 5, 15):
        raise ValueError('sampling must include both pulses')
    paths = pattern_set(15//spacing+1)
    recalled = alarms = repeat = 0
    for start in range(0, paths.shape[1], block):
        x = paths[:, start:start+block]
        n = x.shape[1]
        board = setup(n, 8, (2, 4))
        vm = Machine(reader, n)
        owed, clear = np.zeros((2, n), bool)
        for i, sample in enumerate(x):
            board['game-time',] = START+i*spacing
            board['town-under-attack',] = sample
            vm.scan(board)
            if i != 0:
                owed |= clear & sample
            clear |= ~sample
            if 0 < i*spacing < 15:
                np.testing.assert_equal(vm.goals[PULSE], 0)
                if any(k[0] in ('train', 'research') for k in vm.orders):
                    raise ValueError('extra order')
        due = owed & ~x[-1]
        np.testing.assert_equal(vm.goals[ALARM], x[-1])
        np.testing.assert_equal(vm.goals[RECALLED], due)
        np.testing.assert_equal(vm.goals[MODE], 2*(due | x[-1]))
        if probe:
            np.testing.assert_equal(vm.logs['recalled'], due)
            np.testing.assert_equal(vm.logs['alarm'], x[-1])
        elif vm.logs:
            raise ValueError('unexpected logs')
        recalled += int(due.sum())
        alarms += int(x[-1].sum())
        repeat += int((x[0] & due).sum())
        # Clear the alarm after an already attended production pulse. Its tail must not retrigger.
        for second in ((15+spacing, 30) if spacing < 15 else (30,)):
            board['game-time',] = START+second
            board['town-under-attack',] = x[-1] if second < 30 else False
            vm.scan(board)
        np.testing.assert_equal(vm.goals[MODE], 0)
        np.testing.assert_equal(vm.goals[RECALLED], 0)
    return dict(spacing=spacing, cases=paths.shape[1], live=alarms, recalled=recalled, renewed=repeat)


def run(dest=OUT):
    digests = integrity(PACKING, 'parser-057.json', bundles(dest, NAME))
    archive = readers(dest)
    baseline = old(SHELF)
    counts = 0
    for group, prev in zip(archive, baseline, strict=True):
        for current, before in zip(group, prev, strict=True):
            unchanged(before, current)
            counts += roster_change(current)
    print('rules, slots and expiration verified', counts, flush=True)
    first = cases(archive[0][-1])
    if cases(archive[1][-1], probe=True) != first:
        raise ValueError('different release and log responses')
    sparse = []
    for interval in (3, 5, 15):
        matches = [cases(reader, interval, probe=bool(i)) for i, group in enumerate(archive)
                   for reader in group]
        if not all(t == matches[0] for t in matches):
            raise ValueError('profile changed signal behavior')
        sparse.append(matches[0])
    state = random_decisions(*archive, fields=LOG7, tag='ABP7')
    previous = json.loads(PRIOR.read_text())
    if json.loads(json.dumps(state)) != previous['random']:
        raise ValueError('ordinary decisions changed')
    groups = {k: room(archive[0], r, 128, 992501+i, i) for i, (k, r) in enumerate(ROOMS.items())}
    if json.loads(json.dumps(groups)) != json.loads(ORIGIN.read_text())['rooms']:
        raise ValueError('shared room regression')
    return dict(archives=digests, exhaustive=first, sparse=sparse, private_slots=counts,
                matched_rooms=sum(x['n'] for x in groups.values()), random=state, passed=True)


if __name__ == '__main__':
    data = run()
    save(REPORT, data)
    print(data['exhaustive'], data['sparse'])

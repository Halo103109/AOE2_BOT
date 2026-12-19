"""Run original and new scripts from ZIPs. Verify the only rule change and the observed commands."""
import json

import numpy as np

from tools.generals import ALARM, LOG7, RECALLED, SENTRY_UNTIL
from tools.package_pending import readers as previous
from tools.package_roster import OUT, SHELF, bundles
from tools.package_sentry import FOLDER, NAME, PACKING, readers
from tools.per_program import MODE, PULSE
from tools.per_vm import Machine
from tools.read_probe import read_records
from tools.roster import PLAY
from training.commanders_check import active_defense
from training.field_eval import NUMBERS, POLICY, generate, inject
from training.lines import IDLE, INDEX, STEP, THRESHOLDS
from training.lines_eval import OLD, command
from training.marshal_eval import SEAT
from training.pending_check import REPORT as PRIOR
from training.pending_eval import run_orders
from training.pending_world import ARMS, draw
from training.per_eval import UPGRADES, setup
from training.roster_check import REPORT as ORIGIN, ROOMS, integrity, random_decisions, room
from training.roster_eval import SACRIFICE, costs
from training.series_check import save

REPORT = FOLDER/'verification-056.json'


def unchanged(before, after):
    """Compare parsed commands and facts, ignoring only log strings and four added rules."""
    def real(rules):
        return [r for r in rules if not all(x[0] == 'up-log-data' for x in r.orders)]

    old, new = real(before.rules), real(after.rules)
    extra = [i for i, rule in enumerate(new)
             if any(x[0] in ('set-goal', 'up-modify-goal') and int(x[1]) in (SENTRY_UNTIL, RECALLED)
                    for x in rule.orders)]
    if (before.goals & {SENTRY_UNTIL, RECALLED} or len(extra) != 4
            or [v for i, v in enumerate(new) if i not in extra] != old
            or any(x[0] not in ('set-goal', 'up-modify-goal')
                   or int(x[1]) not in (SENTRY_UNTIL, RECALLED, MODE)
                   for i in extra for x in new[i].orders)):
        raise ValueError('unexpected gameplay change')


def production(vm, n):
    """Read actual train/research actions rather than the score or the intended action."""
    choices = np.full(n, IDLE)
    count = np.zeros(n, int)
    for (op, *args), hits in vm.orders.items():
        if op not in ('train', 'research'):
            continue
        index = (NUMBERS if op == 'train' else UPGRADES).index(args[0])
        choices[hits > 0] = index
        count += hits
    np.testing.assert_equal(count, choices != IDLE)
    return choices


def timing(reader, probe=False, seed=1638017):
    starts = np.repeat(np.arange(STEP), 10)
    lengths = np.tile(np.arange(1, 11), STEP)
    n = len(starts)
    board = setup(n, 6, (3, 7))
    vm = Machine(reader, n)
    due = inactive = extra = changed = 0
    ever = np.zeros(n, bool)
    for t in range(2*STEP+1):
        active = (starts <= t) & (t < starts+lengths)
        board['game-time',] = 1200+t
        board['town-under-attack',] = active
        if t % STEP == 0:
            raw, mask = generate(n, seed+t)
            inject(board, raw, mask, 7)
            for unit in NUMBERS:
                contacts = board['players-unit-type-count', unit]
                contacts[:, 3] = contacts[:, 7]
        vm.scan(board)
        chosen = production(vm, n)
        if t % STEP:
            np.testing.assert_equal(vm.goals[PULSE], 0)
            np.testing.assert_equal(chosen, IDLE)
            if vm.logs:
                raise ValueError('extra decision packet')
            continue
        # Direct interval intersection. No dependency on the simulator's rolling window code.
        wanted = (starts <= t) & (starts+lengths-1 > t-STEP)
        recalled = wanted & ~active
        np.testing.assert_equal(vm.goals[ALARM], active)
        np.testing.assert_equal(vm.goals[RECALLED], recalled)
        np.testing.assert_equal(vm.goals[MODE], 2*wanted)
        np.testing.assert_equal(vm.goals[SENTRY_UNTIL], 0)
        x = np.column_stack((np.ones(n, dtype=bool), raw[:, INDEX] >= THRESHOLDS))
        base = command(x, mask, OLD)
        actual = np.where(wanted, command(x, mask, POLICY), base)
        np.testing.assert_equal(chosen, actual)
        if probe:
            stream = (f'ABP7 {k}={vm.logs[k][i]}' for i in range(n) for k, _ in LOG7)
            if sum(1 for _ in read_records(stream)) != n:
                raise ValueError('missing record')
        elif vm.logs:
            raise ValueError('ordinary script emitted log')
        ever |= wanted
        due += n
        inactive += int((~active & ~wanted).sum())
        extra += int(recalled.sum())
        changed += int((recalled & (base != chosen)).sum())
    if not ever.all() or not changed:
        raise ValueError('no active treatment or missed pulse')
    return dict(seed=seed, cases=n, scans=n*(2*STEP+1), decisions=due, recalled=extra, inactive=inactive,
                changed_orders=changed)


def roster_change(reader):
    # Rows are stable / ceasefire / new ally / dropped seat / third party / restore / elapsed.
    n = 7
    board = setup(n, 8, (1, 7))
    board['player-in-game',][5, 3] = True
    board['game-time',] = 900
    vm = Machine(reader, n).scan(board)
    board['game-time',] = 901
    board['town-under-attack',] = True
    vm.scan(board)
    np.testing.assert_equal(vm.goals[SENTRY_UNTIL], [916, 916, 916, 916, 916, 0, 916])
    board['game-time',] = np.array([915]*6+[916])
    board['town-under-attack',] = False
    board['players-stance',][1, 7] = 3
    for side in ('stance-toward', 'players-stance'):
        board[side,][2, 7] = 2
    board['player-in-game',][3, 7] = False
    board['player-in-game',][4, 4] = True
    board['player-in-game',][5, 3] = False
    vm.scan(board)
    np.testing.assert_equal(vm.goals[RECALLED], [1, 0, 0, 0, 0, 0, 0])
    # A dropped opponent now makes this a duel, which uses seven units independently.
    np.testing.assert_equal(vm.goals[MODE], [2, 0, 0, 2, 0, 0, 0])
    np.testing.assert_equal(vm.goals[SENTRY_UNTIL], 0)
    return n


def run(dest=OUT):
    hashes = integrity(PACKING, 'parser-056.json', bundles(dest, NAME))
    new = readers(dest)
    old = previous(SHELF)
    for group, standard in zip(new, old):
        for current, before in zip(group, standard, strict=True):
            unchanged(before, current)
    plain, logs = new
    cases, shifted = {}, 0
    for c, regular, log in zip(PLAY, plain, logs, strict=True):
        cases[c.name] = timing(regular)
        if timing(log, True) != cases[c.name]:
            raise ValueError('probe changes gameplay')
        shifted += roster_change(regular)+roster_change(log)
        print(c.name, cases[c.name]['changed_orders'], flush=True)
    prior = json.loads(PRIOR.read_text())
    state = random_decisions(plain, logs, fields=LOG7, tag='ABP7')
    if json.loads(json.dumps(state)) != prior['random']:
        raise ValueError('regular missions changed')
    rooms = {name: room(plain, layout, 128, 992501+i, i) for i, (name, layout) in enumerate(ROOMS.items())}
    original = json.loads(ORIGIN.read_text())
    if json.loads(json.dumps(rooms)) != original['rooms']:
        raise ValueError('signal routing regression')
    for captain, reader in zip(PLAY, plain):
        if json.loads(json.dumps(active_defense(reader, 992601))) != original['two_attackers'][captain.name]:
            raise ValueError('instant production regression')
    reference = json.loads(SACRIFICE.read_text())
    if costs(plain) != {k: v for k, v in reference.items() if k != 'archive_sha256'}:
        raise ValueError('pledge behavior changed')
    for layer in range(len(ARMS)):
        scene = draw(995601+layer, 768, layer, balanced=True)
        a, b, reference_moves = [run_orders(scene, prior['selection'], reader=variant[SEAT])
                                 for variant in (plain, logs, old[0])]
        np.testing.assert_equal(a, b)
        np.testing.assert_equal(a, reference_moves)
    return dict(archives=hashes, timing=cases, both_versions_scans=2*sum(c['scans'] for c in cases.values()),
                roster_checks=shifted, matched_rooms=sum(r['n'] for r in rooms.values()),
                repeated_queue=768*len(ARMS), repeated_aid=reference['n'], random=state, passed=True)


if __name__ == '__main__':
    result = run()
    save(REPORT, result)
    print(result['archives'], result['both_versions_scans'])

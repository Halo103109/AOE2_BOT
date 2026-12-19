"""Read built 0.5.1 archives and verify both the military outputs and the two-pulse ledger."""
from collections import Counter

import numpy as np

from tools.commanders_bf import CAPTAINS, OUT, PACKAGE, PROBES, assemble, verify
from tools.generals import LOG6
from tools.per_vm import Machine
from tools.read_probe import read_records
from training.field_eval import NUMBERS, POLICY, generate, inject, scan
from training.general_check import check, random_fixture
from training.lines import IDLE, INDEX, STEP, STEPS, THRESHOLDS
from training.lines_eval import OLD, command
from training.opening_check import FOLDER
from training.per_eval import UPGRADES, setup
from training.series_check import save
from training.waves import Waves

SAMPLES = 4096
LEDGER_SEED, MILITARY_SEED = 942027, 942028
RESULT = FOLDER/'commanders-051.json'


def active_defense(reader, seed=942029, n=192):
    """Switch away from and back to v3. Preserve queues, opponents and intel by slot."""
    machine = Machine(reader, n)
    game = Waves(n, seed, teams=(2, 7, 7), defender=0)
    info = setup(n, 6, (3, 7))
    seen = np.zeros((n, 9, IDLE), dtype=int)
    players = np.array([6, 3, 7])
    rows = np.arange(n)
    issued = Counter()
    for step in range(STEPS):
        alert = 4 <= step < 12 or step >= 16
        info['game-time',] = 1020+step*STEP
        info['town-under-attack',] = alert
        legal = game.legal()
        raw = game.observed(legal)[:n].copy()
        inject(info, raw, legal[:n], 7)
        for j, name in enumerate(NUMBERS):
            info['players-unit-type-count', name] = seen[:, :, j]
        machine.scan(info)
        np.testing.assert_equal(machine.goals[109], 2 if alert else 0)
        target = machine.goals[108]
        if not np.isin(target, (3, 7)).all():
            raise AssertionError('unexpected target')
        intel = seen[rows, target]
        raw[:, 7:11], raw[:, 17:20] = intel[:, :4], intel[:, 4:]
        x = np.column_stack((np.ones(n, dtype=bool), raw[:, INDEX] >= THRESHOLDS))
        expected = command(x, legal[:n], POLICY if alert else OLD)
        actual = np.full(n, IDLE)
        count = np.zeros(n, int)
        for (order, unit), values in machine.orders.items():
            if order == 'train':
                which = NUMBERS.index(unit)
            elif order == 'research':
                which = UPGRADES.index(unit)
            else:
                raise ValueError('unknown order')
            count += values
            actual[values != 0] = which
        np.testing.assert_equal(count, expected != IDLE)
        np.testing.assert_equal(actual, expected)
        issued.update(actual.tolist())
        orders = command(game.features(legal), legal, POLICY)
        orders[:n] = actual
        game.step(orders)
        seen[rows, players[game.contacts[:n]]] = game.last_seen[:n]
    if not sum(issued[j] for j in (4, 5, 6)):
        raise AssertionError('no emergency recruit')
    return dict(n=n, seed=seed, steps=n*STEPS, issued={int(k): v for k, v in sorted(issued.items())})


def paired(fighters, logs):
    history, info = random_fixture(SAMPLES, LEDGER_SEED)
    raw, mask = generate(SAMPLES, MILITARY_SEED)
    result = dict(n=SAMPLES, ledger_seed=LEDGER_SEED, military_seed=MILITARY_SEED)
    for c, plain, probe in zip(CAPTAINS, fighters, logs):
        expect = check(c, plain, history, info)
        vm = Machine(probe, SAMPLES)
        vm.scan(history)
        vm.scan(info)
        for key, value in expect.items():
            np.testing.assert_equal(vm.logs[key], value)
        np.testing.assert_equal(vm.logs['alarm'], info['town-under-attack',])
        stream = (f'ABP6 {key}={vm.logs[key][i]}' for i in range(SAMPLES) for key, _ in LOG6)
        if sum(1 for _ in read_records(stream)) != SAMPLES:
            raise ValueError('partial log')
        for debug, reader in enumerate((plain, probe)):
            board = setup(SAMPLES, np.ones(SAMPLES, int), (2,))
            scan(Machine(reader, SAMPLES), board, raw, mask, np.full(SAMPLES, 2), bool(debug))
        result[c.name] = {int(i): n for i, n in sorted(Counter(expect['mission']).items())}
    return result


def evaluate():
    record = assemble()
    files = verify(OUT/(PACKAGE+'.zip'), CAPTAINS)
    logs = verify(OUT/(PACKAGE+'-Probe.zip'), PROBES)
    record['check'] = paired(files, logs)
    record['defense'] = {c.name: active_defense(reader) for c, reader in zip(CAPTAINS, files)}
    return record


if __name__ == '__main__':
    report = evaluate()
    save(RESULT, report)
    print(report['check'], report['play']['archive_sha256'])

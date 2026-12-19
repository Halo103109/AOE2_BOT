"""Name-free identification from archived command traces and the personal cost of honoring calls."""
from hashlib import sha256
from math import log, sqrt

import numpy as np

from tools.package_roster import FOLDER, bundles, read
from tools.roster import COMMANDERS, PLAY
from training.dossiers import EVENTS, SCENES, collect
from training.rescue import ARMS, dispatch, run, sample
from training.rescue_eval import compare, stats
from training.series_check import save

LABELS = tuple(c.name for c in COMMANDERS)
TESTS = (('knights', 992101, '38', False, False), ('crossbows', 992102, '24', False, False),
         ('basic', 992103, '93', False, False), ('solo', 992201, '38', True, False),
         ('gaps', 992202, '38', False, True))
REPORT = FOLDER/'identification.json'
SACRIFICE = FOLDER/'sacrifice.json'


def fit(train, choices=len(EVENTS)):
    # Axis order is dossier, identity, situation. No private inputs enter the classifier.
    if train.ndim != 3 or not train.shape[0] or train.min() < 0 or train.max() >= choices:
        raise ValueError('invalid training trace')
    count = (train[:, :, :, None] == np.arange(choices)).sum(axis=0)
    return (count+1)/(len(train)+choices)


def score(model, test, seed, *, missing=False, lengths=(1, 3, 6, 12)):
    n, classes, scenarios = test.shape
    if (model.shape[:2] != (classes, scenarios) or np.any(model <= 0)
            or test.min() < 0 or test.max() >= model.shape[2]):
        raise ValueError('unexpected observable action')
    rng = np.random.default_rng(seed)
    keep = rng.random((n, 1, scenarios)) >= (.25 if missing else 0)
    scores = np.zeros((n, classes, classes))
    result = {}
    truth = np.broadcast_to(np.arange(classes), (n, classes))
    for scene in range(scenarios):
        scores += keep[:, :, scene, None]*np.log(model[:, scene].T[test[:, :, scene]])
        if scene+1 not in lengths:
            continue
        tied = np.isclose(scores, scores.max(axis=2, keepdims=True), atol=1e-12, rtol=0)
        guess = np.where(tied, rng.random(scores.shape), -1.).argmax(axis=2)
        matrix = np.zeros((classes, classes), int)
        np.add.at(matrix, (truth.ravel(), guess.ravel()), 1)
        np.testing.assert_array_equal(matrix.sum(axis=1), n)
        accuracy = (guess == truth).mean(axis=1)
        # One independent observation is the bounded average over six matched identities.
        # Hoeffding remains nondegenerate even when every observation is correct.
        width = sqrt(log(40)/(2*n))
        p = accuracy.mean()
        result[str(scene+1)] = dict(correct=int(matrix.trace()), n=n*classes, accuracy=round(float(p), 6),
                                    lower=max(0, round(float(p-width), 6)),
                                    upper=min(1, round(float(p+width), 6)), confusion=matrix.tolist(),
                                    recall=np.round(matrix.diagonal()/n, 6).tolist(),
                                    ties=int((tied.sum(axis=-1) > 1).sum()),
                                    missing=int((~keep[:, :, :scene+1]).sum()))
    return result


def identify(readers):
    reference = collect(readers, 512, 992000)
    model = fit(reference)
    tests = {}
    for group, seed, kit, solo, missing in TESTS:
        obs = collect(readers, 1024, seed, kit, solo)
        rates = score(model, obs, seed+10000, missing=missing)
        tests[group] = dict(seed=seed, kit=kit, solo=solo, lost=missing, by_length=rates)
        print(group, {k: s['accuracy'] for k, s in rates.items()}, flush=True)
    main = tests['knights']['by_length']['12']
    gates = dict(primary=main['accuracy'] >= .75, each=min(main['recall']) >= .60,
                 transfer=all(tests[g]['by_length']['12']['accuracy'] >= main['accuracy']-.05
                              for g in ('crossbows', 'basic')))
    return dict(labels=LABELS, scenarios=SCENES, actions=EVENTS, reference_seed=992000,
                reference_size=len(reference), n=1024, batch=256, gate=gates,
                passed=all(gates.values()), tests=tests,
                training_counts=np.rint(model*(len(reference)+len(EVENTS))-1).astype(int).tolist())


def costs(readers, first_seed=992301, n=1024):
    if len(readers) != len(PLAY):
        raise ValueError('expected six commanders and a control')
    cells = []
    for layer in range(len(ARMS)):
        world = sample(layer, n, seed=first_seed+layer)
        cell = {}
        for captain, reader in zip(PLAY, readers):
            for requested in (False, True):
                order = dispatch(reader, world, layer, requested)
                np.testing.assert_equal(order.promised, bool(captain.promise) and requested)
                np.testing.assert_equal(order.broken, order.promised & ~order.aid)
                cell[captain.name, requested] = run(world, order)
            if not captain.promise:
                for k, v in cell[captain.name, True].items():
                    np.testing.assert_equal(v, cell[captain.name, False][k])
        cells.append(cell)
    totals = {}
    for captain in PLAY:
        name = captain.name
        data = {}
        for label, signal in (('promised', True), ('without', False)):
            data[label] = stats({k: np.concatenate([cell[name, signal][k] for cell in cells])
                                 for k in cells[0][name, signal]})
        data['with_minus_without'] = compare(cells, (name, True), (name, False))
        data['against_control'] = compare(cells, (name, True), (PLAY[-1].name, True))
        data['per_arm'] = {arm: compare([cell], (name, True), (name, False))
                           for arm, cell in zip(ARMS, cells)}
        totals[name] = data
        print(name, data['promised']['n_aid'], data['with_minus_without']['sacrifices'], flush=True)
    return dict(per_arm=n, n=n*len(ARMS), first_seed=first_seed, totals=totals)


if __name__ == '__main__':
    main, _ = read()
    digest = sha256(bundles()[0].read_bytes()).hexdigest()
    measures = identify(main[:-1])
    save(REPORT, dict(archive_sha256=digest, **measures))
    save(SACRIFICE, dict(archive_sha256=digest, **costs(main)))
    print(measures['gate'])

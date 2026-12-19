"""Four paired timing conditions, synchronized replication and an early-sortie stress test."""
from training.campaign import EXP
from training.relay import ARMS, fight, scenario, transmit
from training.rescue import ARMS as TROOPS
from training.series_check import save
from training.waves_eval import difference

PATH = EXP/'commanders-v1/relay.json'
METRICS = ('sent', 'received', 'issued', 'travel', 'direct', 'arrived', 'caught', 'sent_units', 'died',
           'gold_loss', 'personal', 'team', 'damage')


def means(data):
    return {k: round(float(data[k].mean()), 6) for k in METRICS}


def compare(groups, mode='D'):
    delta = {}
    for field in ('sent', 'issued', 'travel', 'caught', 'gold_loss', 'died', 'personal', 'team', 'damage'):
        direction = -1 if field in ('sent', 'issued', 'travel', 'gold_loss') else 1
        parts = [direction*(a[mode][field]-a['A'][field]) for a in groups]
        delta[field] = difference(parts)
    return delta


def measured(seed, n, sync=False):
    groups = []
    for layer, unit in enumerate(TROOPS):
        world, net = scenario(layer, seed+layer, n, sync=sync)
        methods = {}
        for version in ARMS:
            orders = transmit(world, net, layer, version)
            methods[version] = fight(world, layer, orders)
            ratio = methods[version]['caught'].mean()
            print('sync' if sync else 'free', unit, version, 'caught', round(float(ratio), 4), flush=True)
        groups.append(methods)
    per_unit = {k: {v: means(data) for v, data in methods.items()} for k, methods in zip(TROOPS, groups)}
    samples = {code: {k: round(sum(float(x[code][k].mean()) for x in groups)/len(groups), 6)
                      for k in METRICS} for code in ARMS}
    gains = {code+'_A': compare(groups, code) for code in ('B', 'C', 'D')}
    counts = {code: {k: int(sum(x[code][k].sum() for x in groups))
                     for k in ('direct', 'arrived', 'caught', 'died')} for code in ARMS}
    return dict(first_seed=seed, per_unit=n, n=n*len(groups), per_arm=per_unit, aggregate=samples,
                counts=counts, differences=gains)


def unscreened(seed=987801, n=512):
    result = {}
    for layer, unit in enumerate(TROOPS):
        world, net = scenario(layer, seed+layer, n, screened=False)
        result[unit] = {}
        for v in ARMS:
            log = transmit(world, net, layer, v, screened=False)
            result[unit][v] = int((log['diverted'] >= 0).sum())
        print('no screen', unit, result[unit], flush=True)
    return dict(first_seed=seed, n=n*len(TROOPS), details=result,
                diverted={v: sum(r[v] for r in result.values()) for v in ARMS})


def decision(primary, sync):
    a = primary['differences']['D_A']
    b = sync['differences']['D_A']
    tests = dict(earlier=a['issued']['delta'] >= 8, catch=a['caught']['ci95'][0] >= .05,
                 gold=a['gold_loss']['ci95'][0] > 0, each=all(v['D']['gold_loss'] <= v['A']['gold_loss']
                                                            for v in primary['per_arm'].values()),
                 replication=all(b[k]['delta'] >= 0 for k in ('issued', 'caught', 'gold_loss')))
    return dict(gates=tests, passed=all(tests.values()))


def evaluate():
    primary = measured(987601, 1024)
    sync = measured(987701, 512, sync=True)
    stress = unscreened()
    return dict(primary=primary, synchronized=sync, stress=stress, **decision(primary, sync))


if __name__ == '__main__':
    data = evaluate()
    save(PATH, data)
    print(data['gates'], data['primary']['differences']['D_A'])

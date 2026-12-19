"""Release checks for the isolated Saladin change, including every previous pledged intervention."""
import json

from tools.marshal import NAME, PACKING, readers
from tools.package_roster import FOLDER, OUT, bundles
from tools.roster import PLAY
from training.commanders_check import active_defense
from training.marshal_eval import PATH, SEAT, decide
from training.roster_check import REPORT as BASELINE, ROOMS, integrity, random_decisions, room
from training.roster_eval import SACRIFICE, costs
from training.series_check import save

REPORT = FOLDER/'verification-054.json'


def evaluate():
    plain, debug = readers()
    digests = integrity(PACKING, 'parser-054.json', bundles(OUT, NAME))
    results = json.loads(PATH.read_text())
    previous = json.loads(BASELINE.read_text())
    if results['archives'] != [previous['archives'][0], digests[0]]:
        raise ValueError('different archives tested')
    decision = decide(results['recognition'], results['cost'])
    if decision['gates'] != results['gates'] or decision['passed'] != results['passed']:
        raise ValueError('inconsistent acceptance gate')
    rooms = {name: room(plain, layout, 128, 992501+i, i) for i, (name, layout) in enumerate(ROOMS.items())}
    if json.loads(json.dumps(rooms)) != previous['rooms']:
        raise AssertionError('multiplayer regression')
    state = random_decisions(plain, debug)
    for item, counts in previous['random']['orders'].items():
        if item != PLAY[SEAT].name and state['orders'][item] != counts:
            raise AssertionError('other commander changed')
    defended = active_defense(plain[SEAT], 992601)
    if json.loads(json.dumps(defended)) != previous['two_attackers'][PLAY[SEAT].name]:
        raise AssertionError('production changes during an attack')
    reference = json.loads(SACRIFICE.read_text())
    if costs(plain) != {k: v for k, v in reference.items() if k != 'archive_sha256'}:
        raise AssertionError('allied behavior changed')
    return dict(archives=digests, matched_rooms=sum(r['n'] for r in rooms.values()),
                repeated_aid=reference['n'], matched_defense=defended, random=state, **decision)


if __name__ == '__main__':
    result = evaluate()
    save(REPORT, result)
    print(result['archives'], result['passed'])

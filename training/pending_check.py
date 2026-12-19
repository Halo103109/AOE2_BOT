"""Action identification, archive, diplomacy and production checks for the selected release."""
from hashlib import sha256
import json

import numpy as np

from tools.package_pending import NAME, PACKING, readers, selected
from tools.package_roster import OUT, bundles, read
from tools.roster import PLAY
from training.ambient import GROUPS
from training.commanders_check import active_defense
from training.marshal_eval import SEAT, recognition
from training.pending_eval import FOLDER, run_orders
from training.pending_world import ARMS, draw
from training.roster_check import REPORT as BASELINE, ROOMS, integrity, random_decisions, room
from training.roster_eval import SACRIFICE, costs
from training.series_check import save

ACTION = FOLDER/'identity.json'
REPORT = FOLDER/'verification-055.json'


def blindness():
    old, _ = read()
    plain, _ = readers()
    groups = {}
    for j, key in enumerate(GROUPS):
        groups[key] = recognition(old[:-1]+[plain[SEAT]], j, 995401+j, 995501+j)
        print(key, groups[key]['context']['paired'], flush=True)
    solo = groups['duel']['context']
    checks = dict(duel=solo['paired']['ci95'][0] > .02,
                  each=min(solo['candidate']['results']['24']['recalls'][:2]) >= .65,
                  mixed=groups['mixed']['context']['paired']['ci95'][0] >= -.04)
    return dict(archives=[sha256(p.read_bytes()).hexdigest() for p in (bundles()[0], bundles(OUT, NAME)[0])],
                groups=groups, gates=checks, passed=all(checks.values()))


def acceptance():
    mode = selected()
    plain, logs = readers()
    digests = integrity(PACKING, 'parser-055.json', bundles(OUT, NAME))
    previous = json.loads(BASELINE.read_text())
    decision = json.loads(ACTION.read_text())
    if decision['archives'] != [previous['archives'][0], digests[0]]:
        raise ValueError('different archives tested')
    state = random_decisions(plain, logs)
    for item, counts in previous['random']['orders'].items():
        if item != PLAY[SEAT].name and state['orders'][item] != counts:
            raise ValueError('nonintervention behavior changed')
    groups = {name: room(plain, layout, 128, 992501+i, i) for i, (name, layout) in enumerate(ROOMS.items())}
    if json.loads(json.dumps(groups)) != previous['rooms']:
        raise ValueError('signal routing regression')
    defended = active_defense(plain[SEAT], 992601)
    if json.loads(json.dumps(defended)) != previous['two_attackers'][PLAY[SEAT].name]:
        raise ValueError('emergency production regression')
    reference = json.loads(SACRIFICE.read_text())
    if costs(plain) != {k: v for k, v in reference.items() if k != 'archive_sha256'}:
        raise ValueError('pledge behavior changed')
    for layer in range(len(ARMS)):
        scene = draw(995601+layer, 768, layer, balanced=True)
        a, b = [run_orders(scene, mode, reader=version[SEAT]) for version in (plain, logs)]
        np.testing.assert_equal(a, b)
    return dict(archives=digests, selection=mode, repeated_aid=reference['n'],
                matched_rooms=sum(r['n'] for r in groups.values()), defense=defended, random=state,
                repeated_queue=768*len(ARMS), gates=decision['gates'], passed=decision['passed'])


if __name__ == '__main__':
    measure = blindness()
    save(ACTION, measure)
    verdict = acceptance()
    save(REPORT, verdict)
    print(verdict['gates'], verdict['passed'])

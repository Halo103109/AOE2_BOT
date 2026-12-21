"""Read AB-Net's counters from a labelled DE 188329 single-player checkpoint.

No replay, game process, other AI's actions, input paths or player labels
appear in the result. The log may be unavailable. An order is not a spawn.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

from tools import net_decode, net_emit, net_link, net_per as p, save_snapshot as save

ROW = struct.Struct('<71i')
WIDE_LABEL = 'AB-NetC 0.6.6'
COUNTERS = {
    'visits': p.VISITS, 'in_age': p.IN_AGE, 'target_checks': p.HAS_TARGET,
    'missed': p.MISSED, 'calls': p.CALLS, 'eligible': p.ELIGIBLE,
    'alternatives': p.MULTIPLE, 'changes': p.CHANGES, 'issued': p.ISSUED,
    'issued_all': p.ISSUED_ALL,
}


def _blocks(data, tick, *, row=ROW):
    # ABI for this pinned base. Goals 8 through 13 include _true_, loop count,
    # interval, previous and current clock. Require agreement with world time.
    for high in {tick >> 16, max(0, tick - 3000) >> 16}:
        for m in re.finditer(re.escape(struct.pack('<H', high)), data):
            base = m.start() - 2 - 4 * 13
            start = base + 12000 * 4
            if base < 0 or start + max(row.size, 12) > len(data):
                continue
            now = struct.unpack_from('<i', data, base + 13 * 4)[0]
            if not max(1, tick - 3000) <= now <= tick:
                continue
            truth, loops, interval, prev = struct.unpack_from('<4i', data, base + 8 * 4)
            if truth != 1 or loops <= 0 or interval <= 0 or prev != now:
                continue
            sec = struct.unpack_from('<i', data, start + 8)[0]
            if 0 <= sec <= tick // 1000 and abs(sec * 1000 - now) < 2000:
                yield row.unpack_from(data, start)


def _summarize(g, slot, seats, model):
    def at(goal):
        return g[goal - 12000]
    result = dict(slot=slot, seconds=at(p.NOW), status='probe_failed')
    if at(p.HEALTH) == -1:
        return result
    if at(p.HEALTH) != 1:
        raise ValueError('unexpected handshake state')
    c = {key: at(i) for key, i in COUNTERS.items()}
    if not (c['visits'] >= c['in_age'] >= c['target_checks'] >= c['calls'] + c['missed']
            and c['missed'] >= 0 and c['calls'] >= c['eligible'] >= c['alternatives']
            >= c['changes'] >= c['issued'] >= 0
            and c['eligible'] >= c['issued_all'] >= c['issued']):
        raise ValueError('inconsistent AB-Net counters')
    kind, seat, sec, target, ack, *values = g[50:71]
    x, scores = values[:12], values[12:]
    if (kind not in (1, 2, 3) or seat != slot or not 3 <= sec <= result['seconds']
            or ack != 2 or (kind == 1) != (c['calls'] == 0)):
        raise ValueError('inconsistent last packet')
    if kind == 1:
        if target != 0 or tuple(x) != p.PROBES[-1]:
            raise ValueError('wrong fixed probe')
    elif (target == seat or not 1 <= target <= seats or not any(x[4:8])
          or any(flag not in (0, 8) for flag in x[8:])):
        raise ValueError('invalid field input')
    if net_decode.score(model, x) != scores:
        raise ValueError('stored XS scores disagree with independent evaluator')
    return dict(result, status='live' if c['calls'] else 'probe_only', **c,
                last=dict(kind=kind, seconds=sec, target=target, x=x, scores=scores))


def _composition(data, cp):
    """Full-map counts, only for single-population units on 120x120 land.

    An external diagnostic, never supplied to PER. Unknown classes, incomplete
    data and extra population make this diagnostic unavailable for that seat.
    """
    blocks = list(re.finditer(re.escape(save.BLOCK), data))
    ends = [b.start() for b in blocks[2:]] + [len(data)]
    for row, block, end in zip(cp['players'], blocks[1:], ends):
        counts, ids, workers = [0] * 4, set(), 0
        scan = re.compile(b'\x46' + bytes([row['slot']]))
        start = block.end() + save.ATTRS.size
        for m in scan.finditer(data, start, end):
            if m.start() + save.OBJECT.size > end:
                continue
            _, _, unit, inside, hp, state, instance, x, y = save.OBJECT.unpack_from(data, m.start())
            if not (0 < x < 120 and 0 < y < 120 and 0 < instance < 1_000_000
                    and (inside == -1 or 0 < inside < 1_000_000) and state == 2
                    and 0 < hp <= 10000):
                continue
            if instance in ids:
                break
            ids.add(instance)
            if unit in save.VILLAGERS:
                workers += 1
            elif unit in p.UNITS:
                counts[p.UNITS.index(unit)] += 1
        else:
            if (workers == row['civilian_population']
                    and len(ids) - workers == row['military_population']):
                row['map_base_ids'] = counts


def read_wide(path):
    """Read the promoted 12x32 AB-NetC model verified against ab-net-066-train.json."""
    train = net_link.ROOT / 'experiments/teachers/ab-net-066-train.json'
    receipt = json.loads(train.read_bytes())
    if not isinstance(receipt, dict) or receipt.get('promote') is not True:
        raise ValueError('wide model is not promoted')
    files = receipt.get('files')
    expected = files.get('model.json') if isinstance(files, dict) else None
    if not isinstance(expected, str):
        raise ValueError('missing wide model digest')
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError('unexpected wide model bytes')
    model = json.loads(raw)
    if net_emit.validate(model) != (12, 32):
        raise ValueError('unexpected wide architecture')
    return model


def capture(path, *, slot, model, initial=False, land=False, wide=False, shadow=False, fire=False, raid=False, aligned=False, early=False, arc=False):
    """Inspect a pinned AB-Net package. Initial trial only detects a skipped probe."""
    if arc:
        if initial or wide or shadow or fire or raid or aligned or early:
            raise ValueError('use exactly one release label')
        from tools.net_arc_per import IDENTITY
    elif early:
        if initial or wide or shadow or fire or raid or aligned:
            raise ValueError('use exactly one release label')
        from tools.net_early_per import IDENTITY
    elif aligned:
        if initial or wide or shadow or fire or raid:
            raise ValueError('use exactly one release label')
        from tools.net_raid_per import ALIGNED as IDENTITY
    elif raid:
        if initial or wide or shadow or fire:
            raise ValueError('use exactly one release label')
        from tools.net_raid_per import IDENTITY
    elif fire:
        if initial or wide or shadow:
            raise ValueError('use exactly one release label')
        from tools.net_fire_per import IDENTITY
    elif shadow:
        if initial or wide:
            raise ValueError('use exactly one release label')
        from tools.net_shadow import IDENTITY
    if initial and wide:
        raise ValueError('initial and wide cannot be combined')
    data = save._load(path)
    if initial:
        label = 'AB-Net 0.6.4'
    elif shadow or fire or raid or aligned or early or arc:
        label = ' '.join(IDENTITY[:2])
    elif wide:
        label = WIDE_LABEL
    else:
        label = f'{net_link.NAME} {net_link.VERSION}'
    cp = save._snapshot(data, expected_ai=(slot, label))
    if land:
        _composition(data, cp)
    matches = []
    for g in _blocks(data, cp['world_ms']):
        if initial:
            if not all(g[i] == -1 for i in (0, 1, 3, 7, 8, 9, 29)):
                continue
            matches.append(dict(slot=slot, seconds=g[2], status='uninitialized'))
        elif g[p.STAMP - 12000] == p.INITIALIZED and g[1] == slot:
            matches.append(_summarize(g, slot, len(cp['players']), model))
    if len(matches) != 1:
        raise ValueError('missing or ambiguous AB-Net goal block')
    return dict(cp, network=matches[0])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('save', type=Path)
    parser.add_argument('--slot', type=int, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--initial', action='store_true', help='only for the first 0.6.4 build')
    mode.add_argument('--wide', action='store_true', help='only for the wide 0.6.6 build')
    parser.add_argument('--land', action='store_true', help='120x120 full-map line counts')
    parser.add_argument('--model', type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        if args.initial:
            model = None
        elif args.wide:
            model_path = (args.model if args.model is not None
                          else net_link.ROOT / 'data/training/ab-net-066-v1/model.json')
            model = read_wide(model_path)
        else:
            model_path = args.model if args.model is not None else net_link.MODEL
            model = net_link.read_model(model_path)
        row = capture(args.save, slot=args.slot, model=model,
                      initial=args.initial, land=args.land, wide=args.wide)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(row, allow_nan=False))


if __name__ == '__main__':
    main()

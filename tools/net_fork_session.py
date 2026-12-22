"""Separate read-only K advice from the original J2 order stream."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

from tools import (net_ablation_session as prior, net_arc_per, net_arc_wire, net_decode,
                   net_early_per, net_early_wire, net_fire_wire, net_fork_shadow as observer,
                   net_fork_wire, net_house_wire, net_raid_wire, net_session, net_wire, project_data)


def audit(raw, model):
    original, rows = net_fork_wire.split(raw)
    older, _ = net_house_wire.split(original)
    earlier, _ = net_arc_wire.split(older)
    _, samples = net_early_wire.split(earlier)
    expected = [(r['seat'], r['serial']) for r in samples
                if (r['kind'], r['hostile'], r['civ']) == (1, 1, 7) and min(r['raw'][:9]) >= 0]
    if ([(r['seat'], r['serial']) for r in rows] != expected or len(set(expected)) != len(rows)):
        raise ValueError('missing or duplicated fork diagnostics')
    for r in rows:
        if r['ack'] == 2 and net_decode.score(model, r['x']) != r['scores']:
            raise ValueError('score differs from frozen weights')
    return original, rows


def summarize(raw, model, prior_models):
    original, rows = audit(raw, model)
    result = prior.summarize(original, observer.ARM, prior_models)
    if any(r['seat'] != result['seat'] for r in rows):
        raise ValueError('inconsistent observer seat')
    return dict(schema='ab.fork.observation.v1', seat=result['seat'], tag=observer.NAME,
                sha256=sha256(raw).hexdigest(), bytes=len(raw), base=result,
                observed=len(rows), valid=sum(r['valid'] for r in rows),
                missing_ack=sum(r['ack'] != 2 for r in rows),
                preferred_skirm=sum(r['advice'] for r in rows), order_authority=False,
                scope='raw early observations, not legal choices, issued orders or completions')


# A new start writes four probes, then the primary startup record.
_START = (net_fire_wire.HEAD, net_raid_wire.ALIGNED_RAID,
          net_early_per.HEAD, net_arc_per.HEAD, net_wire.HEAD)
_PREFIX = struct.Struct('<4i')


def split_starts(raw):
    """Split only at an aligned, complete K startup. No byte search or record filtering."""
    starts = []
    pos = 0
    while pos < len(raw):
        if len(raw) - pos < _PREFIX.size:
            raise ValueError('truncated K frame header')
        magic, seat, seconds, kind = _PREFIX.unpack_from(raw, pos)
        size = net_fork_wire.LENGTH.get(magic)
        if size is None or pos + size > len(raw):
            raise ValueError('unknown or incomplete K frame')
        if magic == net_fire_wire.HEAD and kind == 0:
            offset = pos
            for expected in _START:
                if offset + net_fork_wire.LENGTH[expected] > len(raw):
                    raise ValueError('incomplete K startup')
                fields = (1, seat, seconds) if expected == net_wire.HEAD else (seat, seconds, 0)
                if _PREFIX.unpack_from(raw, offset) != (expected, *fields):
                    raise ValueError('inconsistent K startup')
                offset += net_fork_wire.LENGTH[expected]
            starts.append(pos)
        pos += size
    if not starts or starts[0] != 0:
        raise ValueError('expected a complete K startup at byte zero')
    return [raw[i:j] for i, j in zip(starts, [*starts[1:], len(raw)], strict=True)]


def run(path, directory=None, *, split=False):
    root = project_data.data_root(directory)
    folder = root/'training/ab-net-075-v1'
    receipt = json.loads((folder/'package.json').read_bytes())
    b = (folder/'model.json').read_bytes()
    if (receipt['name'] != observer.NAME or receipt['new_order_authority'] is not False
            or receipt['model_sha256'] != sha256(b).hexdigest()):
        raise ValueError('package or model changed')
    raw = net_session.read(path, observer.NAME)
    model = json.loads(b)
    prior_models = net_session.models(root, net_session.ARC)
    if split:
        # Verify every segment independently. A corrupt part invalidates the entire report.
        return [summarize(part, model, prior_models) for part in split_starts(raw)]
    return summarize(raw, model, prior_models)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace', type=Path)
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--split-starts', action='store_true',
                   help='report every complete consecutive K start separately, in file order')
    args = p.parse_args()
    print(json.dumps(run(args.trace, args.data_dir, split=args.split_starts), indent=2, allow_nan=False))

"""Read AB-NetC range opportunity counters from a verified DE 188329 save.

Builds on tools.net_capture.capture(..., wide=True) and reuses its pinned goal
anchor lookup to read goals 12077..12082. Never reads replays or live memory.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import zlib

from tools import net_capture, net_link, net_per as p, net_range as r, save_snapshot as save

ROW = struct.Struct(f'<{r.REDIRECTED - 12000 + 1}i')
RANGE_GOALS = {
    'top_arch': r.TOP_ARCH,
    'both': r.BOTH,
    'funds': r.FUNDS,
    'contact': r.CONTACT,
    'options': r.OPTIONS,
    'redirected': r.REDIRECTED,
}


def _read_checked(path):
    path = Path(path)
    if path.suffix.lower() != '.aoe2spgame':
        raise ValueError('Expected a single-player .aoe2spgame save')
    with path.open('rb') as handle:
        st = os.fstat(handle.fileno())
        if st.st_size > save.LIMIT:
            raise ValueError('Oversize save')
        raw = handle.read(save.LIMIT + 1)
    if len(raw) > save.LIMIT:
        raise ValueError('Oversize save')
    sig = (st.st_dev, st.st_ino, st.st_mtime_ns, len(raw), sha256(raw).digest())
    return sig, raw


def _decompress(raw):
    decoder = zlib.decompressobj(-15)
    try:
        data = decoder.decompress(raw, save.LIMIT + 1)
    except zlib.error as exc:
        raise ValueError('Invalid DE save') from exc
    if (not decoder.eof or decoder.unused_data or len(data) > save.LIMIT
            or not data.startswith(save.HEADER)):
        raise ValueError('Incomplete or unsupported save, expected DE build 188329')
    return data


def read_window(path, *, slot, model, land=False, shadow=False, fire=False, raid=False, aligned=False, early=False, arc=False):
    """Verify an AB-NetC save and attach its six range opportunity counters."""
    if sum((fire, shadow, raid, aligned, early, arc)) > 1:
        raise ValueError('choose one release')
    selected = dict(arc=arc, early=early, aligned=aligned, raid=raid, fire=fire, shadow=shadow)
    mode = next((k for k, enabled in selected.items() if enabled), 'wide')
    sig_before, _ = _read_checked(path)
    cp = net_capture.capture(path, slot=slot, model=model, land=land,
                             **{mode: True})
    if cp['network']['status'] == 'probe_failed':
        return cp
    sig_after, raw = _read_checked(path)
    if sig_after != sig_before:
        raise ValueError('save file changed during read')
    data = _decompress(raw)
    matches = []
    row = ROW
    if fire or raid or aligned or early or arc:
        from tools import net_fire_per
        row = struct.Struct(f'<{max(net_fire_per.AVAILABILITY.values()) - 12000 + 1}i')
    for g in net_capture._blocks(data, cp['world_ms'], row=row):
        if g[p.STAMP - 12000] == p.INITIALIZED and g[1] == slot:
            if net_capture._summarize(g, slot, len(cp['players']), model) != cp['network']:
                raise ValueError('AB-Net goal block changed during read')
            matches.append(g)
    if len(matches) != 1:
        raise ValueError('missing or ambiguous AB-NetC range goal block')
    g = matches[0]
    counts = {key: g[goal - 12000] for key, goal in RANGE_GOALS.items()}
    calls = cp['network']['calls']
    if not (calls >= counts['top_arch'] >= counts['both'] >= counts['funds']
            >= counts['options'] >= counts['redirected'] >= 0
            and calls >= counts['contact'] >= counts['options']):
        raise ValueError('inconsistent AB-NetC range counters')
    network = dict(cp['network'], range=counts)
    if fire or raid or aligned or early or arc:
        network['availability'] = net_fire_per.read_capacity(g, counts)
    return dict(cp, network=network)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('save', type=Path)
    parser.add_argument('--slot', type=int, required=True)
    parser.add_argument('--land', action='store_true', help='120x120 full-map line counts')
    parser.add_argument('--fire', action='store_true', help='read AB-NetE 0.6.8')
    parser.add_argument('--arc', action='store_true', help='read AB-NetI 0.7.1')
    parser.add_argument('--early', action='store_true', help='read AB-NetH 0.7.0')
    parser.add_argument('--aligned', action='store_true', help='read AB-NetG 0.6.9b')
    parser.add_argument('--raid', action='store_true', help='read AB-NetF 0.6.9')
    parser.add_argument('--shadow', action='store_true', help='read AB-NetD 0.6.7')
    parser.add_argument('--model', type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        model_path = (args.model if args.model is not None
                      else net_link.ROOT / 'data/training/ab-net-066-v1/model.json')
        model = net_capture.read_wide(model_path)
        row = read_window(args.save, slot=args.slot, model=model, land=args.land, shadow=args.shadow,
                          fire=args.fire, raid=args.raid, aligned=args.aligned, early=args.early, arc=args.arc)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(row, allow_nan=False))


if __name__ == '__main__':
    main()

"""Locally verify one AI's own XS telemetry for a single AB-Net match."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path

from tools import (net_capture, net_decode, net_dual_summary, net_dual_wire, net_fire_audit,
                   net_fire_per, net_fire_wire, net_link, net_order_audit, net_order_window,
                   net_raid_audit, net_raid_per, net_raid_wire, net_response, net_shadow, net_wire,
                   net_arc_per, net_arc_wire, net_early_per, net_early_wire, project_data)

MAX_FILE = 32*1024*1024
ALIGNED, EARLY, ARC = net_raid_per.ALIGNED[0], net_early_per.IDENTITY[0], net_arc_per.IDENTITY[0]
FORMATS = {ALIGNED: ('ab-net-069b-frames', 'ab.net.frames.v5'),
           EARLY: ('ab-net-070-frames', 'ab.net.frames.v6'),
           ARC: ('ab-net-071-frames', 'ab.net.frames.v7'),
           'AB-NetK': ('ab-net-075-frames', 'ab.net.frames.v9'),
           'AB-NetK0': ('ab-net-075q-frames', 'ab.net.frames.v10q'),
           'AB-NetK1': ('ab-net-075a-frames', 'ab.net.frames.v10'),
           **{f'AB-NetJ{arm}': (f'ab-net-074-{arm}-frames', f'ab.net.frames.v8.{arm}')
              for arm in range(4)}}


def read(path, tag):
    """Only accept this model's diagnostics or a checked project archive."""
    path = Path(path)
    if tag not in FORMATS or not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_FILE:
        raise ValueError('unknown or oversized telemetry')
    if path.name == tag+'.xsdat':
        with path.open('rb') as f:
            raw = f.read(MAX_FILE+1)
        if not raw or len(raw) > MAX_FILE:
            raise ValueError('empty or oversized telemetry')
        return raw
    if path.name != 'result.json':
        raise ValueError('expect a matching XS trace or an archived result')
    manifest = project_data.verify(path.parent)
    payload = json.loads(path.read_bytes())
    if (manifest['group'] != 'matches' or not isinstance(payload, dict)
            or (manifest['kind'], payload.get('schema')) != FORMATS[tag]):
        raise ValueError('telemetry from another release')
    raw = base64.b64decode(payload['recording'], validate=True)
    if not raw or len(raw) != payload['bytes'] or sha256(raw).hexdigest() != payload['sha256']:
        raise ValueError('trace digest or length mismatch')
    return raw


def models(root, tag):
    if tag not in (ALIGNED, EARLY, ARC):
        raise ValueError('unsupported release')
    def path(v):
        return Path(root)/'training'/f'ab-net-{v}-v1'/'model.json'
    result = dict(primary=net_capture.read_wide(path('066')), aux=net_shadow.read(path('067'), net_link.SHADOW_TRAIN),
                  fire=net_fire_per.read(path('068'), net_link.FIRE_TRAIN),
                  raid=net_raid_per.read(path('069'), net_link.RAID_TRAIN))
    if tag in (EARLY, ARC):
        result['early'] = net_early_per.read(path('070'), net_link.EARLY_TRAIN)
    if tag == ARC:
        result['arc'] = net_arc_per.read(path('071'), net_link.ARC_TRAIN, net_link.RAID_TRAIN)
    return result


def summarize(raw, *, primary, aux, fire, raid, early=None, arc=None):
    """Verify each score against the matching network and join serial numbers by seat."""
    if arc is not None and early is None:
        raise ValueError('arc observation requires early telemetry')
    source, arcs = (raw, []) if arc is None else net_arc_wire.split(raw)
    prev, current = (source, []) if early is None else net_early_wire.split(source)
    earlier, pursuit, orders = net_raid_wire.split(prev)
    dual, maneuver = net_fire_wire.split(earlier)
    old, _ = net_dual_wire.split(dual)
    frames = net_wire.decode(old)
    if (not frames or frames[0]['kind'] != 1 or not pursuit or 'tile_x' not in pursuit[0]
            or not maneuver or any('default_flag' not in r for r in orders)):
        raise ValueError('incomplete or old release')
    seat = frames[0]['seat']
    if any(r['seat'] != seat for seq in (frames, maneuver, pursuit, orders, current, arcs) for r in seq):
        raise ValueError('use one independently recorded seat at a time')
    if any(net_decode.score(primary, r['x']) != r['scores'] for r in frames):
        raise ValueError('primary score drift')
    observed, = net_dual_summary.summarize(dual, primary, aux)
    if observed['answered'] != observed['calls'] or observed['drift']:
        raise ValueError('unanswered or misaligned auxiliary observation')
    third, = net_fire_audit.summarize(maneuver, fire, net_fire_per.PROBE)
    if third['failed'] or third['drift']:
        raise ValueError('maneuver score or encoding failure')
    fourth = net_raid_audit.summarize(pursuit, raid, net_raid_per.PROBE)
    result = dict(schema='ab.net.diagnostics.v1', tag=ARC if arc is not None else EARLY if early is not None else ALIGNED,
                  sha256=sha256(raw).hexdigest(), bytes=len(raw), seat=seat, frames=len(frames),
                  seconds=max(r['seconds'] for seq in (frames, maneuver, pursuit, orders) for r in seq),
                  primary=observed.pop('primary'), auxiliary=observed,
                  maneuver=third, pursuit=fourth, production=net_order_audit.summarize(orders, frames),
                  phases=net_order_window.summarize(orders, frames), response=net_response.response(frames, orders))
    if early is not None:
        from tools import net_first_audit, net_wave_audit
        result['early'] = net_early_wire.summarize(current, orders, early)
        result['followup_windows'] = net_wave_audit.summarize(orders, current)
        result['first_response'] = net_first_audit.summarize(frames, orders, current)
    if arc is not None:
        from tools import net_return_audit
        from tools.net_escape_window import measure, contacts
        result['arc'] = net_arc_wire.summarize(arcs, pursuit, arc)
        result['contacts'] = contacts(pursuit)
        result['waypoints'] = net_return_audit.summarize(arcs, pursuit)
        if result['arc']['barrier_mismatch']:
            result['escape'] = dict(acted=False, unavailable='native_branch_mismatch')
        else:
            result['escape'] = measure(arcs, pursuit, arc)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace', type=Path)
    p.add_argument('--release', choices=(ALIGNED, EARLY, ARC), required=True)
    p.add_argument('--data-dir', type=Path)
    args = p.parse_args(argv)
    data = project_data.data_root(args.data_dir)
    result = summarize(read(args.trace, args.release), **models(data, args.release))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()

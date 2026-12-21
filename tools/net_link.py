"""Build the local, instrumented AB-Net candidate from the immutable 0.6.0 pair."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from tools import learned_link as base, native_inventory, net_decode, net_emit, net_install
from tools import net_aux, net_per as per, net_range, net_shadow, xs_archive
from tools import net_fire_per, net_fire_xs, net_raid_per, net_raid_xs
from tools import net_arc_per, net_arc_xs, net_early_per, net_early_xs
from tools.learned_link import _once, _require

ROOT = base.core.ROOT
NAME, VERSION, MOD = 'AB-NetB', '0.6.4b', 'AOE2_BOT-Net-064b'
SOURCE = base.core.ARCHIVE
ARCHIVE = SOURCE.with_name(MOD + '.zip')
MODEL = ROOT / 'data/training/ab-net-064-v1/model.json'
TRAIN = ROOT / 'experiments/teachers/ab-net-064-train.json'
LOCK = TRAIN.with_name('ab-net-064b.json')
IDENTITY = f'(up-change-name "{NAME} {VERSION}")'.encode('ascii')
INCLUDE = f'(include "{NAME}.xs")\r\n'.encode('ascii')
START = b'; Rule #0\r\n'
ORDER = b'(up-modify-goal ___ra1___ c:= 6782)'
WIDE = ('AB-NetC', '0.6.6', 'AOE2_BOT-Net-066')
WIDE_MODEL = MODEL.parent.with_name('ab-net-066-v1') / 'model.json'
WIDE_TRAIN = TRAIN.with_name('ab-net-066-train.json')
WIDE_LOCK = TRAIN.with_name('ab-net-066.json')
WIDE_ARCHIVE = ARCHIVE.with_name(WIDE[2] + '.zip')
SHADOW_MODEL = MODEL.parent.with_name('ab-net-067-v1') / 'model.json'
SHADOW_TRAIN = TRAIN.with_name('ab-net-067-train.json')
SHADOW_LOCK = TRAIN.with_name('ab-net-067.json')
SHADOW_ARCHIVE = ARCHIVE.with_name(net_shadow.IDENTITY[2] + '.zip')


FIRE_MODEL = MODEL.parent.with_name('ab-net-068-v1') / 'model.json'
FIRE_TRAIN = TRAIN.with_name('ab-net-068-train.json')
FIRE_LOCK = TRAIN.with_name('ab-net-068.json')
FIRE_ARCHIVE = ARCHIVE.with_name(net_fire_per.IDENTITY[2] + '.zip')
RAID_MODEL = MODEL.parent.with_name('ab-net-069-v1') / 'model.json'
RAID_TRAIN = TRAIN.with_name('ab-net-069-train.json')
RAID_LOCK = TRAIN.with_name('ab-net-069.json')
RAID_ARCHIVE = ARCHIVE.with_name(net_raid_per.IDENTITY[2] + '.zip')
ALIGNED_LOCK = TRAIN.with_name('ab-net-069b.json')
ALIGNED_ARCHIVE = ARCHIVE.with_name(net_raid_per.ALIGNED[2] + '.zip')

EARLY_MODEL = MODEL.parent.with_name('ab-net-070-v1') / 'model.json'
EARLY_TRAIN = TRAIN.with_name('ab-net-070-train.json')
EARLY_LOCK = TRAIN.with_name('ab-net-070.json')
EARLY_ARCHIVE = ARCHIVE.with_name(net_early_per.IDENTITY[2] + '.zip')

ARC_MODEL = MODEL.parent.with_name('ab-net-071-v1') / 'model.json'
ARC_TRAIN = TRAIN.with_name('ab-net-071-train.json')
ARC_LOCK = TRAIN.with_name('ab-net-071.json')
ARC_ARCHIVE = ARCHIVE.with_name(net_arc_per.IDENTITY[2] + '.zip')


def identity(wide, shadow, fire=None, raid=None, aligned=False, early=None, arc=None):
    _require(arc is None or early is not None, 'arc observation requires early order telemetry')
    _require(early is None or aligned, 'early observation requires aligned order telemetry')
    _require(not aligned or raid is not None, 'aligned capture requires pursuit observer')
    if raid is not None:
        _require(wide and shadow is not None and fire is not None, 'pursuit requires all observers')
        if arc is not None:
            return net_arc_per.IDENTITY
        if early is not None:
            return net_early_per.IDENTITY
        return net_raid_per.ALIGNED if aligned else net_raid_per.IDENTITY
    if fire is not None:
        _require(wide and shadow is not None, 'maneuver observer requires both networks')
        return net_fire_per.IDENTITY
    if shadow is not None:
        _require(wide, 'shadow observations require the 0.6.6 active model')
        return net_shadow.IDENTITY
    return WIDE if wide else (NAME, VERSION, MOD)


def read_model(path):
    raw = path.read_bytes()
    _require(sha256(raw).hexdigest() == json.loads(TRAIN.read_bytes())['files']['model.json'],
             'unexpected model bytes')
    model = json.loads(raw)
    _require(net_emit.validate(model) == (12, 24), 'unexpected architecture')
    return model


def xs(model, *, shadow=None, fire=None, raid=None, aligned=False, early=None, arc=None):
    core = net_emit.render(model)
    _require(net_decode.decode(core) == model, 'read-back mismatch')
    extra = ()
    if shadow is not None:
        second = net_aux.render(shadow)
        _require(net_aux.decode(second) == shadow, 'auxiliary read-back mismatch')
        core += '\n' + second
        extra = net_shadow.LOG
    if fire is not None:
        third = net_fire_xs.render(fire)
        _require(net_fire_xs.decode(third) == fire, 'maneuver read-back mismatch')
        core += '\n' + third + '\n' + net_fire_per.logger()
    if raid is not None:
        fourth = net_raid_xs.render(raid)
        _require(net_raid_xs.decode(fourth) == raid, 'pursuit read-back mismatch')
        core += '\n' + fourth + '\n' + net_raid_per.logger(aligned=aligned)
    if early is not None:
        _require(aligned and raid is not None, 'early XS requires aligned order telemetry')
        fifth = net_early_xs.render(early)
        _require(net_early_xs.decode(fifth) == early, 'early read-back mismatch')
        core += '\n' + fifth + '\n' + net_early_per.logger()
    if arc is not None:
        _require(early is not None, 'arc XS requires early order telemetry')
        sixth = net_arc_xs.render(arc)
        _require(net_arc_xs.decode(sixth) == arc, 'arc read-back mismatch')
        core += '\n' + sixth + '\n' + net_arc_per.logger()
    return (core + '\n' + per.logger(extra=extra)).replace('\n', '\r\n').encode('ascii')


def extension(model, *, wide=False, shadow=None, fire=None, raid=None, aligned=False, early=None, arc=None):
    identity(wide, shadow, fire, raid, aligned, early, arc)
    if shadow is not None:
        probes = net_shadow.probe(shadow)
        if fire is not None:
            probes += net_fire_per.probe(fire)
        if raid is not None:
            probes += net_raid_per.probe(raid)
        if early is not None:
            probes += net_early_per.probe(early)
        if arc is not None:
            probes += net_arc_per.probe(arc)
        observe = net_shadow.observe(floor_bins=fire is not None)
        if fire is not None:
            observe = net_fire_per.capacity() + observe
        sections = [per.bootstrap(model, init=net_range.init(), extra=probes),
                    per.collect(pace=net_range.pace(), intel=net_shadow.intel())
                    + per.decide(option=net_range.option() + observe),
                    per.observe_order(match=net_range.match()), net_range.before_duc()]
    elif wide:
        sections = [per.bootstrap(model, init=net_range.init()),
                    per.collect(pace=net_range.pace()) + per.decide(option=net_range.option()),
                    per.observe_order(match=net_range.match()), net_range.before_duc()]
    else:
        sections = [per.bootstrap(model), per.collect() + per.decide(), per.observe_order()]
    if fire is not None:
        encounter = net_raid_per.encounter(aligned=aligned) if raid is not None else ()
        retreat = {}
        if arc is not None:
            encounter += net_arc_per.encounter()
            retreat = dict(checked=net_arc_per.phase(3), timer=net_arc_per.phase(4))
        sections += net_fire_per.sections(encounter=encounter, point=net_raid_per.FX if aligned else 15950, **retreat)
    addr = [base.RULES + 1]
    def locate(parts):
        for text in parts:
            addr.append(addr[-1] + native_inventory.checked(text.encode('ascii'))['rules'])

    locate(sections)
    if raid is not None:
        timing = net_early_per.observe() if early is not None else ()
        extra = [net_raid_per.before(addr[2], aligned=aligned, observe=timing), net_raid_per.after(),
                 net_raid_per.target(aligned=aligned)]
        if arc is not None:
            extra.append(net_arc_per.enter())
        locate(extra)
        sections += extra
    _require(addr[-1] < 10000, 'exceeds rule budget')
    skip = per.rule([per.TRUE], f'(up-jump-direct c: {addr[-1]})')
    finish = per.rule([per.TRUE], '(do-nothing)')
    body = skip + ''.join(sections) + finish
    _require(max(map(len, body.splitlines())) < 255, 'long PER line')
    return body.replace('\n', '\r\n').encode('ascii'), addr


def patch(raw, model, *, reverse=False, wide=False, shadow=None, fire=None, raid=None, aligned=False, early=None, arc=None):
    body, addr = extension(model, wide=wide, shadow=shadow, fire=fire, raid=raid, aligned=aligned, early=early, arc=arc)
    name, version, _ = identity(wide, shadow, fire, raid, aligned, early, arc)
    name_change = f'(up-change-name "{name} {version}")'.encode('ascii')
    include = f'(include "{name}.xs")\r\n'.encode('ascii')
    old, new = ORDER, f'(up-modify-goal ___ra1___ c:= {addr[2]})'.encode()
    if wide:
        old += b'\r\n\t\t' + net_range.NATIVE.encode()
        new += f'\r\n\t\t(up-jump-direct c: {addr[3]})'.encode()
    edits = [(base.OLD_ID, name_change), (START, include + START),
             (per.RETURN.encode(), f'(up-jump-direct c: {addr[0]})'.encode()),
             (base.ANCHOR, base.ANCHOR.replace(b'(do-nothing)',
                                              f'(up-jump-direct c: {addr[1]})'.encode())),
             (old, new),
             (base.END, body + base.END)]
    if fire is not None:
        if not reverse:
            net_fire_per.verify(raw)
        if raid is not None:
            if not reverse:
                net_raid_per.verify(raw, aligned=aligned)
                if early is not None:
                    net_early_per.verify(raw)
                if arc is not None:
                    net_arc_per.verify(raw)
            if arc is not None:
                raw = net_arc_per.attach(raw, addr[11], reverse)
            raw = net_raid_per.attach(raw, addr[8:11], reverse=reverse, aligned=aligned)
        raw = net_fire_per.attach(raw, addr[4:8], reverse=reverse,
                                  tile=net_raid_per.CAPTURE if aligned else net_raid_per.TILE if raid is not None else None)
    if reverse:
        edits = [(new, old) for old, new in reversed(edits)]
    for before, after in edits:
        raw = _once(raw, before, after)
    return raw


def verify_source(raw):
    base.verify_base(raw)
    _require(not re.search(rb'(?<!\d)121\d\d(?!\d)|\(\s*include\b', raw, re.I),
             'private input or include collision')
    symbols = {k.decode(): int(v) for k, v in re.findall(
        rb'\(defconst\s+([\w-]+)\s+(-?\d+)\)', raw.partition(START)[0])}
    required = {'var1280': 15861, 'var4999': 15861, '___ra1___': 2, 'target': -207,
                'player-number': 22, 'unit-type-count': 25, 'research-complete': 3,
                'diplomacy_stance-enemy': 3, '_fcn_script_body_': 3628}
    required.update(var1275=15855, var4994=15855, varTmp2502=84, var4989=40,
                    _fcn_DUC_train=687)
    required.update(zip(per.LINES, (-287, -295, -299, -297)))
    _require(all(symbols.get(k) == v for k, v in required.items()), 'native ABI mismatch')
    _require(b'(up-target-point 0 action-train g: var1275)' in raw, 'DUC train marker changed')


def assemble(source, model, *, wide=False, shadow=None, fire=None, raid=None, aligned=False, early=None, arc=None):
    files, _ = base.core.check(source, base.core.recipe())
    original = files['AB-Core.per']
    verify_source(original)
    return xs_archive.make_zip(identity(wide, shadow, fire, raid, aligned, early, arc)[0], files['AB-Core.ai'],
                               patch(original, model, wide=wide, shadow=shadow, fire=fire, raid=raid, aligned=aligned, early=early, arc=arc),
                               xs(model, shadow=shadow, fire=fire, raid=raid, aligned=aligned, early=early, arc=arc))


def receipt(blob, model, *, wide=False, shadow=None, fire=None, raid=None, aligned=False, early=None, arc=None):
    name, version, mod = identity(wide, shadow, fire, raid, aligned, early, arc)
    train = WIDE_TRAIN if wide else TRAIN
    files = xs_archive.read_zip(blob, name)
    raw, script = files[name + '.per'], files[name + '.xs']
    _require(script == xs(model, shadow=shadow, fire=fire, raid=raid, aligned=aligned, early=early, arc=arc), 'XS, model or trace drift')
    original = patch(raw, model, reverse=True, wide=wide, shadow=shadow, fire=fire, raid=raid, aligned=aligned, early=early, arc=arc)
    verify_source(original)
    _require(patch(original, model, wide=wide, shadow=shadow, fire=fire, raid=raid, aligned=aligned, early=early, arc=arc) == raw, 'PER round trip')
    body, addr = extension(model, wide=wide, shadow=shadow, fire=fire, raid=raid, aligned=aligned, early=early, arc=arc)
    inv = native_inventory.checked(raw)
    scan = base.core.inspect_per(raw)
    _require(inv['rules'] == addr[-1] + 1 and scan['direct'] == 276 and scan['loads'] == 0,
             'native orders, includes or addresses changed')
    _require(scan['xs'] == body.count(b'(xs-script-call '), 'unexpected XS call count')
    observed = {}
    if shadow is not None:
        observed = dict(aux_mode='observe', aux_model_sha256=json.loads(
            SHADOW_TRAIN.read_bytes())['files']['model.json'],
            aux_probe=dict(x=list(net_shadow.PROBE), y=net_emit.score(shadow, net_shadow.PROBE)))
    if fire is not None:
        observed.update(fire_mode='observe', resource_bins='floor',
                        fire_model_sha256=json.loads(FIRE_TRAIN.read_bytes())['files']['model.json'],
                        fire_probe=dict(x=list(net_fire_per.PROBE), y=net_emit.score(fire, net_fire_per.PROBE)))
    hooks = [0, base.ENTRY, 6781]
    if fire is not None:
        hooks.extend(net_fire_per.HASHES)
    if raid is not None:
        hooks.extend(net_raid_per.HASHES)
        if aligned:
            observed.update(position_source='pre_native_precise_pair',
                            position_audit='object_tiles', order_audit='reserve_and_escrow_flags')
        observed.update(raid_mode='observe', order_log='duc_train',
                        raid_model_sha256=json.loads(RAID_TRAIN.read_bytes())['files']['model.json'],
                        raid_probe=dict(x=list(net_raid_per.PROBE), y=net_emit.score(raid, net_raid_per.PROBE)))
    if early is not None:
        record = json.loads(EARLY_TRAIN.read_bytes())
        observed.update(early_mode='observe', early_site='before_duc_order',
                        early_model_sha256=record['files']['model.json'],
                        early_passed=record['test']['eligible'],
                        early_probe=dict(x=list(net_early_per.PROBE),
                                         y=net_emit.score(early, net_early_per.PROBE)))
    if arc is not None:
        record = json.loads(ARC_TRAIN.read_bytes())
        hooks.extend(net_arc_per.HASHES)
        observed.update(arc_mode='observe', arc_stages=[2436, 2465, 2476],
                        arc_model_sha256=record['files']['model.json'],
                        arc_passed=record['test']['eligible'],
                        arc_probe=dict(x=list(net_arc_per.PROBE), y=net_emit.score(arc, net_arc_per.PROBE)))
    return dict(**observed, schema='ab.net.shell.v1', name=name, version=version, mod=mod,
                zip_sha256=sha256(blob).hexdigest(), per_sha256=sha256(raw).hexdigest(),
                base_sha256=sha256(original).hexdigest(), xs_sha256=sha256(script).hexdigest(),
                model_sha256=json.loads(train.read_bytes())['files']['model.json'],
                xs_bytes=len(script), hooks=hooks, addresses=addr,
                added_rules=inv['rules'] - base.RULES, inventory=inv, xs_calls=scan['xs'],
                probes=[dict(x=list(p), y=net_emit.score(model, p)) for p in per.PROBES])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['build', 'check', 'install', 'verify'])
    parser.add_argument('--source', type=Path, default=SOURCE)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--wide', action='store_true', help='AB-NetC 0.6.6 guarded range trial')
    modes.add_argument('--shadow', action='store_true', help='AB-NetD 0.6.7 observer, active 0.6.6')
    modes.add_argument('--fire', action='store_true', help='AB-NetE 0.6.8 maneuver observer')
    modes.add_argument('--raid', action='store_true', help='AB-NetF 0.6.9 visible pursuit observer')
    modes.add_argument('--aligned', action='store_true', help='AB-NetG 0.6.9b paired coordinate observer')
    modes.add_argument('--early', action='store_true', help='AB-NetH 0.7.0 Feudal order observer')
    modes.add_argument('--arc', action='store_true', help='AB-NetI 0.7.1 multidirectional pursuit observer')
    parser.add_argument('--arc-model', type=Path)
    parser.add_argument('--early-model', type=Path)
    parser.add_argument('--raid-model', type=Path)
    parser.add_argument('--fire-model', type=Path)
    parser.add_argument('--aux-model', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--local', type=Path)
    args = parser.parse_args(argv)
    if args.arc_model is not None and not args.arc:
        parser.error('--arc-model requires --arc')
    args.early = args.early or args.arc
    aligned = args.aligned or args.early
    if args.early_model is not None and not args.early:
        parser.error('--early-model requires --early')
    args.raid = args.raid or aligned
    if args.command in ('install', 'verify') and args.local is None:
        parser.error('--local is required for installation and verification')
    try:
        if args.raid_model is not None and not args.raid:
            parser.error('--raid-model requires --raid')
        if args.aux_model is not None and not (args.shadow or args.fire or args.raid):
            parser.error('--aux-model requires --shadow, --fire or --raid')
        if args.fire_model is not None and not (args.fire or args.raid):
            parser.error('--fire-model requires --fire or --raid')
        shadow = fire = raid = early = arc = None
        wide = args.wide or args.shadow or args.fire or args.raid
        if wide:
            from tools.net_capture import read_wide
            model = read_wide(args.model or WIDE_MODEL)
            lock, archive = WIDE_LOCK, args.archive or WIDE_ARCHIVE
            if args.shadow or args.fire or args.raid:
                shadow = net_shadow.read(args.aux_model or SHADOW_MODEL, SHADOW_TRAIN)
                lock, archive = SHADOW_LOCK, args.archive or SHADOW_ARCHIVE
            if args.fire or args.raid:
                fire = net_fire_per.read(args.fire_model or FIRE_MODEL, FIRE_TRAIN)
                lock, archive = FIRE_LOCK, args.archive or FIRE_ARCHIVE
            if args.raid:
                raid = net_raid_per.read(args.raid_model or RAID_MODEL, RAID_TRAIN)
                lock, archive = RAID_LOCK, args.archive or RAID_ARCHIVE
                if aligned:
                    lock, archive = ALIGNED_LOCK, args.archive or ALIGNED_ARCHIVE
                if args.early:
                    early = net_early_per.read(args.early_model or EARLY_MODEL, EARLY_TRAIN)
                    lock, archive = EARLY_LOCK, args.archive or EARLY_ARCHIVE
                if args.arc:
                    arc = net_arc_per.read(args.arc_model or ARC_MODEL, ARC_TRAIN, RAID_TRAIN)
                    lock, archive = ARC_LOCK, args.archive or ARC_ARCHIVE
        else:
            model = read_model(args.model or MODEL)
            lock, archive = LOCK, args.archive or ARCHIVE
        if args.command == 'build':
            blob = assemble(args.source.read_bytes(), model, wide=wide, shadow=shadow, fire=fire, raid=raid, aligned=aligned, early=early, arc=arc)
        else:
            with archive.open('rb') as f:
                blob = f.read(xs_archive.MAX_BLOB + 1)
        proof = receipt(blob, model, wide=wide, shadow=shadow, fire=fire, raid=raid, aligned=aligned, early=early, arc=arc)
        _require(json.loads(lock.read_bytes()) == proof, 'release differs from receipt')
        if args.command == 'build':
            base.core.save(archive, blob)
        if args.command in ('install', 'verify'):
            action = net_install.install if args.command == 'install' else net_install.verify
            action(args.local, proof['mod'], proof['name'], blob, proof['zip_sha256'])
        print(json.dumps(dict(command=args.command, rules=proof['inventory']['rules'],
                              sha256=proof['zip_sha256'])))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

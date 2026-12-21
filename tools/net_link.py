"""Build the local, instrumented AB-Net candidate from the immutable 0.6.0 pair."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from tools import learned_link as base, native_inventory, net_decode, net_emit, net_install
from tools import net_aux, net_per as per, net_range, net_shadow, xs_archive
from tools import net_fire_per, net_fire_xs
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


def identity(wide, shadow, fire=None):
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


def xs(model, *, shadow=None, fire=None):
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
    return (core + '\n' + per.logger(extra=extra)).replace('\n', '\r\n').encode('ascii')


def extension(model, *, wide=False, shadow=None, fire=None):
    identity(wide, shadow, fire)
    if shadow is not None:
        probes = net_shadow.probe(shadow)
        if fire is not None:
            probes += net_fire_per.probe(fire)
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
        sections += net_fire_per.sections()
    addr = [base.RULES + 1]
    for text in sections:
        addr.append(addr[-1] + native_inventory.checked(text.encode('ascii'))['rules'])
    _require(addr[-1] < 10000, 'exceeds rule budget')
    skip = per.rule([per.TRUE], f'(up-jump-direct c: {addr[-1]})')
    finish = per.rule([per.TRUE], '(do-nothing)')
    body = skip + ''.join(sections) + finish
    _require(max(map(len, body.splitlines())) < 255, 'long PER line')
    return body.replace('\n', '\r\n').encode('ascii'), addr


def patch(raw, model, *, reverse=False, wide=False, shadow=None, fire=None):
    body, addr = extension(model, wide=wide, shadow=shadow, fire=fire)
    name, version, _ = identity(wide, shadow, fire)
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
        raw = net_fire_per.attach(raw, addr[4:8], reverse=reverse)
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


def assemble(source, model, *, wide=False, shadow=None, fire=None):
    files, _ = base.core.check(source, base.core.recipe())
    original = files['AB-Core.per']
    verify_source(original)
    return xs_archive.make_zip(identity(wide, shadow, fire)[0], files['AB-Core.ai'],
                               patch(original, model, wide=wide, shadow=shadow, fire=fire),
                               xs(model, shadow=shadow, fire=fire))


def receipt(blob, model, *, wide=False, shadow=None, fire=None):
    name, version, mod = identity(wide, shadow, fire)
    train = WIDE_TRAIN if wide else TRAIN
    files = xs_archive.read_zip(blob, name)
    raw, script = files[name + '.per'], files[name + '.xs']
    _require(script == xs(model, shadow=shadow, fire=fire), 'XS, model or trace drift')
    original = patch(raw, model, reverse=True, wide=wide, shadow=shadow, fire=fire)
    verify_source(original)
    _require(patch(original, model, wide=wide, shadow=shadow, fire=fire) == raw, 'PER round trip')
    body, addr = extension(model, wide=wide, shadow=shadow, fire=fire)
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
    return dict(**observed, schema='ab.net.shell.v1', name=name, version=version, mod=mod,
                zip_sha256=sha256(blob).hexdigest(), per_sha256=sha256(raw).hexdigest(),
                base_sha256=sha256(original).hexdigest(), xs_sha256=sha256(script).hexdigest(),
                model_sha256=json.loads(train.read_bytes())['files']['model.json'],
                xs_bytes=len(script), hooks=[0, base.ENTRY, 6781] + (list(net_fire_per.HASHES) if fire is not None else []),
                addresses=addr,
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
    parser.add_argument('--fire-model', type=Path)
    parser.add_argument('--aux-model', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--local', type=Path)
    args = parser.parse_args(argv)
    if args.command in ('install', 'verify') and args.local is None:
        parser.error('--local is required for installation and verification')
    try:
        if args.aux_model is not None and not (args.shadow or args.fire):
            parser.error('--aux-model requires --shadow or --fire')
        if args.fire_model is not None and not args.fire:
            parser.error('--fire-model requires --fire')
        shadow = fire = None
        wide = args.wide or args.shadow or args.fire
        if wide:
            from tools.net_capture import read_wide
            model = read_wide(args.model or WIDE_MODEL)
            lock, archive = WIDE_LOCK, args.archive or WIDE_ARCHIVE
            if args.shadow or args.fire:
                shadow = net_shadow.read(args.aux_model or SHADOW_MODEL, SHADOW_TRAIN)
                lock, archive = SHADOW_LOCK, args.archive or SHADOW_ARCHIVE
            if args.fire:
                fire = net_fire_per.read(args.fire_model or FIRE_MODEL, FIRE_TRAIN)
                lock, archive = FIRE_LOCK, args.archive or FIRE_ARCHIVE
        else:
            model = read_model(args.model or MODEL)
            lock, archive = LOCK, args.archive or ARCHIVE
        if args.command == 'build':
            blob = assemble(args.source.read_bytes(), model, wide=wide, shadow=shadow, fire=fire)
        else:
            with archive.open('rb') as f:
                blob = f.read(xs_archive.MAX_BLOB + 1)
        proof = receipt(blob, model, wide=wide, shadow=shadow, fire=fire)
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

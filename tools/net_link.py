"""Build the local, instrumented AB-Net candidate from the immutable 0.6.0 pair."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from tools import learned_link as base, native_inventory, net_decode, net_emit, net_install
from tools import net_per as per, xs_archive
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


def read_model(path):
    raw = path.read_bytes()
    _require(sha256(raw).hexdigest() == json.loads(TRAIN.read_bytes())['files']['model.json'],
             'unexpected model bytes')
    model = json.loads(raw)
    _require(net_emit.validate(model) == (12, 24), 'unexpected architecture')
    return model


def xs(model):
    core = net_emit.render(model)
    _require(net_decode.decode(core) == model, 'read-back mismatch')
    return (core + '\n' + per.logger()).replace('\n', '\r\n').encode('ascii')


def extension(model):
    sections = [per.bootstrap(model), per.collect() + per.decide(), per.observe_order()]
    addr = [base.RULES + 1]
    for text in sections:
        addr.append(addr[-1] + native_inventory.checked(text.encode('ascii'))['rules'])
    _require(addr[3] < 10000, 'exceeds rule budget')
    skip = per.rule([per.TRUE], f'(up-jump-direct c: {addr[3]})')
    finish = per.rule([per.TRUE], '(do-nothing)')
    body = skip + ''.join(sections) + finish
    _require(max(map(len, body.splitlines())) < 255, 'long PER line')
    return body.replace('\n', '\r\n').encode('ascii'), addr


def patch(raw, model, *, reverse=False):
    body, addr = extension(model)
    edits = [(base.OLD_ID, IDENTITY), (START, INCLUDE + START),
             (per.RETURN.encode(), f'(up-jump-direct c: {addr[0]})'.encode()),
             (base.ANCHOR, base.ANCHOR.replace(b'(do-nothing)',
                                              f'(up-jump-direct c: {addr[1]})'.encode())),
             (ORDER, f'(up-modify-goal ___ra1___ c:= {addr[2]})'.encode()),
             (base.END, body + base.END)]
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
    required.update(zip(per.LINES, (-287, -295, -299, -297)))
    _require(all(symbols.get(k) == v for k, v in required.items()), 'native ABI mismatch')
    _require(b'(up-target-point 0 action-train g: var1275)' in raw, 'DUC train marker changed')


def assemble(source, model):
    files, _ = base.core.check(source, base.core.recipe())
    original = files['AB-Core.per']
    verify_source(original)
    return xs_archive.make_zip(NAME, files['AB-Core.ai'], patch(original, model), xs(model))


def receipt(blob, model):
    files = xs_archive.read_zip(blob, NAME)
    raw, script = files[NAME + '.per'], files[NAME + '.xs']
    _require(script == xs(model), 'XS, model or trace drift')
    original = patch(raw, model, reverse=True)
    verify_source(original)
    _require(patch(original, model) == raw, 'PER round trip')
    body, addr = extension(model)
    inv = native_inventory.checked(raw)
    scan = base.core.inspect_per(raw)
    _require(inv['rules'] == addr[-1] + 1 and scan['direct'] == 276 and scan['loads'] == 0,
             'native orders, includes or addresses changed')
    _require(scan['xs'] == body.count(b'(xs-script-call '), 'unexpected XS call count')
    return dict(schema='ab.net.shell.v1', name=NAME, version=VERSION, mod=MOD,
                zip_sha256=sha256(blob).hexdigest(), per_sha256=sha256(raw).hexdigest(),
                base_sha256=sha256(original).hexdigest(), xs_sha256=sha256(script).hexdigest(),
                model_sha256=json.loads(TRAIN.read_bytes())['files']['model.json'],
                xs_bytes=len(script), hooks=[0, base.ENTRY, 6781], addresses=addr,
                added_rules=inv['rules'] - base.RULES, inventory=inv, xs_calls=scan['xs'],
                probes=[dict(x=list(p), y=net_emit.score(model, p)) for p in per.PROBES])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['build', 'check', 'install', 'verify'])
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--local', type=Path)
    args = parser.parse_args(argv)
    if args.command in ('install', 'verify') and args.local is None:
        parser.error('--local is required for installation and verification')
    try:
        model = read_model(args.model)
        if args.command == 'build':
            blob = assemble(args.source.read_bytes(), model)
        else:
            with args.archive.open('rb') as f:
                blob = f.read(xs_archive.MAX_BLOB + 1)
        proof = receipt(blob, model)
        _require(json.loads(LOCK.read_bytes()) == proof, 'release differs from receipt')
        if args.command == 'build':
            base.core.save(args.archive, blob)
        if args.command in ('install', 'verify'):
            action = net_install.install if args.command == 'install' else net_install.verify
            action(args.local, MOD, NAME, blob, proof['zip_sha256'])
        print(json.dumps(dict(command=args.command, rules=proof['inventory']['rules'],
                              sha256=proof['zip_sha256'])))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

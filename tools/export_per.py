"""Build the offline static land-map candidates. Only generated files are packaged."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from training.campaign import EXP
from tools.per_economy import economy, late_economy, launch
from tools.per_program import VARIANTS, Program, production, roster, set_target, start
from tools.per_vm import Reader

DEST = EXP.parent/'build/AOE2_BOT-03'
AI = Path('resources/_common/ai')


def compile_program(variant):
    program = Program()
    start(program)
    roster(program)
    set_target(program)
    economy(program)
    production(program, variant)
    late_economy(program)
    launch(program)
    return program.text()


def build(dest=DEST, variants=VARIANTS, render=compile_program):
    """Produce deterministic CRLF files and a ZIP with resources/ at the root."""
    folder = dest/AI
    folder.mkdir(parents=True, exist_ok=True)
    report = {}
    data = {}
    for item in variants:
        body = render(item)
        reader = Reader(body)
        content = body.replace('\n', '\r\n').encode('ascii')
        report[item.name] = dict(**reader.summary(), sha256=hashlib.sha256(content).hexdigest(),
                                 size=len(content), longest_line=max(map(len, body.splitlines())))
        data[item.name+'.ai'] = b''
        data[item.name+'.per'] = content
    archive = dest.parent/(dest.name+'.zip')
    with ZipFile(archive, 'w') as bundle:
        for name in sorted(data):
            info = ZipInfo((AI/name).as_posix())
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = ZIP_DEFLATED
            (folder/name).write_bytes(data[name])
            bundle.writestr(info, data[name])
    with ZipFile(archive) as bundle:
        if bundle.testzip() is not None or len(bundle.namelist()) != 2*len(variants):
            raise ValueError('bad mod archive')
        for name, content in data.items():
            if bundle.read((AI/name).as_posix()) != content or (folder/name).read_bytes() != content:
                raise ValueError('mod output mismatch')
    return dict(scripts=report, archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEST)
    args = parser.parse_args()
    print(json.dumps(build(args.out), indent=2))
    print(args.out)

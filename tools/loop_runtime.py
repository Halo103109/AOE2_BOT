"""Build an offline Colab runtime from pinned Git trees plus an approved study profile.

Only source matching the study's engine is included. No working-tree scans,
user game files, accounts, raw teachers, checkpoints or Git credentials.
"""
from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from training.loop.archive import read
from training.loop.protocol import digest, require

PROJECT = Path(__file__).resolve().parents[1]
CORE = ('training/loop', 'tools/project_data.py')
TOOLS = ('tools/loop_handoff.py', 'tools/loop_device.py',
         'tools/loop_reference.py', 'tools/loop_cached_fit.py')


def _source(repo, revision, paths):
    """Read named tracked files at a full local commit, never the working copy."""
    require(re.fullmatch('[0-9a-f]{40}', revision), 'use a full pinned commit')
    raw = subprocess.check_output(['git', '-C', str(repo), 'archive', '--format=tar', revision, '--', *paths])
    with tarfile.open(fileobj=BytesIO(raw), mode='r:') as src:
        for item in src:
            name = PurePosixPath(item.name)
            if item.isdir() or name.suffix not in ('.py', '.json') or {'tests', 'examples', '__pycache__'} & set(name.parts):
                continue
            require(item.isfile() and not name.is_absolute() and '..' not in name.parts
                    and all(re.fullmatch('[a-zA-Z0-9_.-]+', part) for part in name.parts)
                    and any(name == PurePosixPath(p) or PurePosixPath(p) in name.parents for p in paths),
                    'unsafe runtime source member')
            yield name.as_posix(), src.extractfile(item).read()


def _tree(files, root):
    return digest({k.removeprefix(root): sha256(v.replace(b'\r\n', b'\n')).hexdigest()
                   for k, v in files.items() if k.startswith(root)})


def runtime(study, output, *, bot, sim, engine, profile, tools=None, policy_handoff=False, project=PROJECT):
    """Only allow profiles and source trees that reproduce the frozen protocol."""
    record = read(study/'protocol.json.gz')
    plan, key = record['plan'], digest(record)
    require(study.name == plan['name']+'-'+key[:16], 'study folder and protocol disagree')
    files = {'AOE2_BOT/'+k: v for k, v in _source(project, bot, CORE)}
    files.update({'AOE2_sim/'+k: v for k, v in _source(engine, sim, ('sim',))})
    computed = digest(dict(sim=_tree(files, 'AOE2_sim/sim/'), loop=_tree(files, 'AOE2_BOT/training/loop/')))
    require(computed == record['engine'], 'runtime code does not match the frozen study')
    require(not policy_handoff or tools, 'the policy handoff needs pinned tools')
    if tools:
        names = (*TOOLS, 'tools/loop_policy_handoff.py') if policy_handoff else TOOLS
        files.update({'AOE2_BOT/'+k: v for k, v in _source(project, tools, names)})
        require(all('AOE2_BOT/'+k in files for k in names), 'missing runtime tools')
    required = {'AOE2_BOT/training/loop/__main__.py', 'AOE2_BOT/tools/project_data.py',
                'AOE2_sim/sim/session/__init__.py'}
    require(required <= set(files), 'missing runtime components')
    rules = (profile/'match.rules.json').read_bytes()
    book = (profile/'combined.json').read_bytes()
    require(digest(json.loads(rules)) == digest(record['rules']), 'unexpected rule data')
    opening = plan.get('opening')
    source = json.loads(book)
    if opening:
        require(digest(source) == opening['book'], 'unexpected source book')
        source['start'].extend(opening['add'])
        if 'safe_radius' in opening:
            source['landscape']['safe_radius'] = opening['safe_radius']
    require(digest(source) == digest(record['book']) == record['profile']['book'], 'unexpected opening data')
    files['AOE2_BOT/build/sim-data/work-v1/match.rules.json'] = rules
    files['AOE2_BOT/build/sim-data/work-v1/combined.json'] = book
    files['AOE2_BOT/experiments/learning/pilot.json'] = json.dumps(
        plan, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    identity = dict(study=key, bot=bot, sim=sim, tools=tools, engine=computed,
                    files={k: sha256(v).hexdigest() for k, v in sorted(files.items())})
    files['AOE2_BOT/runtime-manifest.json'] = json.dumps(identity, sort_keys=True).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'x') as target:
        for name, content in sorted(files.items()):
            item = ZipInfo(name)
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            target.writestr(item, content, compress_type=ZIP_DEFLATED)
    with output.open('rb') as f:
        return dict(study=key, engine=computed, entries=len(files),
                    bytes=output.stat().st_size, sha256=file_digest(f, 'sha256').hexdigest())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('study', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--engine', required=True, type=Path)
    p.add_argument('--profile', required=True, type=Path)
    p.add_argument('--bot', required=True)
    p.add_argument('--sim', required=True)
    p.add_argument('--tools', help='Optional commit with the handoff and device-check utilities')
    p.add_argument('--policy-handoff', action='store_true', help='Include the first PPO exchange tool')
    print(json.dumps(runtime(**vars(p.parse_args(argv))), sort_keys=True))


if __name__ == '__main__':
    main()

"""One immutable directory per export: manifest.json, frames, labels and the audit-only event list.

Publishing never replaces anything. Reading always re-checks every hash and every row. The writer,
`verify` and the model reader all go through manifest(), labels() and frames() here.

A package is open (train, dev, calibration) or sealed (test only), never both. A sealed package
names the study registry that guards it, and nothing here reads its rows once it is published.
"""
from __future__ import annotations

from collections import defaultdict
import gzip
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp

from training.loop.protocol import digest, encode, fingerprint, require
from training.loop.splits import check

from . import outcome, schema

FILES = dict(frames='frames.jsonl.gz', labels='labels.jsonl.gz', events='events.jsonl.gz')
MANIFEST = 'manifest.json'
MANIFEST_KEYS = frozenset(('schema', 'feature_schema', 'input_schema', 'feature_names', 'feature_units', 'windows_s',
                           'grid_size', 'grid_channels', 'grid_layout', 'purpose', 'seal', 'split_salt', 'engine',
                           'rule', 'controller', 'producer', 'families', 'matches', 'files', 'package'))
MATCH_KEYS = frozenset(('match_id', 'family', 'split', 'seed', 'source', 'recording', 'session', 'world', 'opening',
                        'engine', 'intervened', 'frames', 'frame_weight', 'missed_minutes', 'end_tick'))
FILE_KEYS = frozenset(('name', 'records', 'bytes', 'sha256', 'content_sha256'))
PURPOSES = ('data', 'fixture')
REGISTERED = tuple(schema.PROFILES.values())
PARTIAL = '.partial-'


def producer():
    """Content of the code that decides what a package says."""
    here = Path(__file__).resolve().parent
    files = sorted(here.glob('*.py'))
    return dict(module='training.referee_data', files={p.name: sha256(
        p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in files})


def weights(matches):
    """Each family weighs 1, shared by its matches with frames and then by their frames."""
    per = defaultdict(int)
    for m in matches:
        per[m['family']] += m['frames'] > 0
    return [1/(per[m['family']]*m['frames']) if m['frames'] else 0. for m in matches]


def check_matches(matches, salt):
    """One opening is one family and one partition, whatever its seats, mirror, forks or names."""
    require(matches, 'empty package')
    check([dict(family=m['family'], seed=m['seed'], match=m['match_id'], split=m['split'],
                source='sim-branch' if m['intervened'] and m['source'] == 'sim' else m['source'])
           for m in matches], salt=salt)
    for key, message in (('match_id', 'the same game twice'), ('recording', 'the same recording twice'),
                         ('session', 'the same recorded session twice'), ('world', 'the same played game twice')):
        require(len({m[key] for m in matches}) == len(matches), message)
    owners = {}
    for m in matches:
        require(owners.setdefault(m['opening'], m['family']) == m['family'],
                'one opening under two families')


def check_seal(splits, seal):
    """Decided from the manifest alone, before any row file is touched."""
    splits = set(splits)
    require(splits == {schema.SEALED} or schema.SEALED not in splits,
            'mixed package: the sealed test partition needs its own package')
    require((seal is not None) == (schema.SEALED in splits) and (seal is None or fingerprint(seal)),
            'sealed test partition without its registry' if seal is None else 'invalid seal')


def file_sha256(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def store_rows(path, rows):
    count, plain = 0, sha256()
    with path.open('xb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0, compresslevel=6) as f:
        for row in rows:
            line = (row if isinstance(row, bytes) else encode(row))+b'\n'
            f.write(line)
            plain.update(line)
            count += 1
    return dict(records=count, bytes=path.stat().st_size, sha256=file_sha256(path),
                content_sha256=plain.hexdigest())


def write(folder, results, *, purpose, salt, engine, rule, controller, seal=None,
          profile=schema.V1):
    """Fill an empty staging folder from replay results. The caller publishes it afterwards."""
    folder = Path(folder)
    require(folder.is_dir() and not any(folder.iterdir()), 'staging folder is not empty')
    results = sorted(results, key=lambda r: r['match']['match_id'])
    matches = [dict(r['match'], frames=len(r['frames'])) for r in results]
    for m, w in zip(matches, weights(matches)):
        m['frame_weight'] = w
    check_matches(matches, salt)
    check_seal((m['split'] for m in matches), seal)
    files = {name: dict(name=FILES[name], **store_rows(folder/FILES[name], (row for r in results for row in r[name])))
             for name in FILES}
    families = sorted({(m['family'], m['split']) for m in matches})
    body = dict(schema=profile.package, feature_schema=profile.feature_schema,
                input_schema=schema.INPUT_SCHEMA, feature_names=list(profile.names),
                feature_units=profile.units, windows_s=list(schema.WINDOWS_S), grid_size=schema.GRID,
                grid_channels=list(profile.channels), grid_layout=list(schema.GRID_LAYOUT),
                purpose=purpose, seal=seal, split_salt=salt, engine=engine, rule=rule, controller=controller,
                producer=producer(), families=[dict(family=f, split=s) for f, s in families],
                matches=matches, files=files)
    (folder/MANIFEST).write_bytes(encode(dict(body, package=digest(body)))+b'\n')
    return verify(folder, staged=True)


def _strict(pairs):
    out = dict(pairs)
    require(len(out) == len(pairs), 'duplicate field')
    return out


def _parse(line):
    def constant(name):
        raise ValueError(f'{name} is not a number')
    return json.loads(line, object_pairs_hook=_strict, parse_constant=constant)


def _check_controllers(value):
    require(isinstance(value, dict) and set(value) == {'runner', 'versions'} and isinstance(value['runner'], str)
            and value['runner'].strip() and isinstance(value['versions'], list), 'invalid controller record')
    rows = value['versions']
    require(all(isinstance(r, dict) and set(r) == {'version', 'type'} and isinstance(r['version'], str)
                and r['type'] in schema.CONTROLLERS for r in rows)
            and [r['version'] for r in rows] == sorted({r['version'] for r in rows}), 'invalid controller record')


def _check_source(m, profile):
    """The engine, rules and exporter are pinned. A caller cannot widen them."""
    engine, made = m['engine'], m['producer']
    require(isinstance(engine, dict) and fingerprint(engine.get('build'))
            and engine == dict(profile.engine, build=engine['build']), 'another engine than the registered one')
    require(profile.build in (None, engine['build']), 'games of a producer that is not registered')
    require(m['rule'] == profile.rule, 'other rules than the registered ones')
    require(isinstance(made, dict) and set(made) == {'module', 'files'} and made['module'] == profile.producer
            and isinstance(made['files'], dict) and made['files'] and all(map(fingerprint, made['files'].values())),
            'unknown producer')
    _check_controllers(m['controller'])
    require(all(r['engine'] == engine['build'] for r in m['matches']), 'match recorded on another engine build')


def manifest(folder, *, purposes=PURPOSES, profiles=REGISTERED):
    """The checked manifest alone. It opens no row file and proves nothing about them yet."""
    folder = Path(folder)
    require(folder.is_dir() and {p.name for p in folder.iterdir()} == {MANIFEST, *FILES.values()}
            and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()), 'unexpected package members')
    m = _parse((folder/MANIFEST).read_bytes())
    require(isinstance(m, dict) and set(m) == MANIFEST_KEYS, 'unknown manifest field')
    require(m['package'] == digest({k: v for k, v in m.items() if k != 'package'}), 'manifest digest mismatch')
    require(m['schema'] in {p.package for p in profiles}, 'unknown package schema')
    require(m['purpose'] in PURPOSES, 'unknown package purpose')
    require(m['purpose'] in purposes, f'a {m["purpose"]} package is not accepted here')
    profile = profile_of(m, profiles)
    require(m['feature_names'] == list(profile.names) and m['feature_units'] == profile.units
            and m['grid_channels'] == list(profile.channels), 'feature list differs from its registered schema')
    require(m['input_schema'] == schema.INPUT_SCHEMA and m['windows_s'] == list(schema.WINDOWS_S)
            and m['grid_size'] == schema.GRID and m['grid_layout'] == list(schema.GRID_LAYOUT),
            'another input schema, window or grid layout')
    require(isinstance(m['files'], dict) and set(m['files']) == set(FILES)
            and all(set(m['files'][k]) == FILE_KEYS and m['files'][k]['name'] == v for k, v in FILES.items()),
            'invalid manifest')
    require(isinstance(m['matches'], list) and m['matches'], 'empty package')
    for row in m['matches']:
        require(isinstance(row, dict) and set(row) == MATCH_KEYS and all(fingerprint(row[k]) for k in (
            'match_id', 'recording', 'session', 'world', 'opening', 'engine'))
            and all(type(row[k]) is int and row[k] >= 0 for k in ('frames', 'end_tick')), 'invalid match record')
        require(row['source'] == ('sim' if m['purpose'] == 'data' else 'synthetic'), 'fixture and real data are mixed')
    check_seal((r['split'] for r in m['matches']), m['seal'])
    _check_source(m, profile)
    check_matches(m['matches'], m['split_salt'])
    require(m['families'] == [dict(family=f, split=s) for f, s in sorted(
        {(r['family'], r['split']) for r in m['matches']})], 'family list differs from the matches')
    require([r['frame_weight'] for r in m['matches']] == weights(m['matches']), 'changed weights')
    return m


def profile_of(m, profiles=REGISTERED):
    found = [p for p in profiles if (p.package, p.feature_schema) == (m['schema'], m['feature_schema'])]
    require(found, 'unregistered feature schema')
    return found[0]


def rows(folder, name, record):
    """Stream one file whose bytes were compared with the manifest first."""
    path = Path(folder)/FILES[name]
    require(path.stat().st_size == record['bytes'] and file_sha256(path) == record['sha256'],
            f'{name} file digest mismatch')
    count, plain = 0, sha256()
    with gzip.open(path, 'rb') as f:
        for line in f:
            count += 1
            plain.update(line)
            yield _parse(line)
    require(count == record['records'] and plain.hexdigest() == record['content_sha256'], f'{name} records changed')


def labels(folder, m):
    """{match: {side: label}}, each derived again from the ending the engine recorded."""
    known, out = {r['match_id']: r for r in m['matches']}, defaultdict(dict)
    for row in rows(folder, 'labels', m['files']['labels']):
        require(isinstance(row, dict) and set(row) == schema.LABEL_KEYS and row['match_id'] in known
                and row['outcome'] in schema.OUTCOMES and isinstance(row['reason'], str)
                and type(row['perspective']) is int and type(row['end_tick']) is int, 'invalid label')
        require(row['perspective'] not in out[row['match_id']], 'duplicate label')
        out[row['match_id']][row['perspective']] = row
    require(set(out) == set(known), 'missing label')
    for key, pair in out.items():
        outcome.check(pair, known[key])
    return dict(out)


def frames(folder, m, ends, profile=schema.V1):
    """Every frame in file order, checked against its match record, labels and declared policies."""
    known, count, last, fixed = {r['match_id']: r for r in m['matches']}, defaultdict(int), {}, {}
    policies = {(r['version'], r['type']) for r in m['controller']['versions']}
    for frame in rows(folder, 'frames', m['files']['frames']):
        schema.check_frame(frame, profile)
        key, context = frame['match_id'], frame['context']
        require(key in known and all(frame[k] == known[key][k] for k in ('family', 'split')),
                'frame of an unknown game or partition')
        require(last.get(key, -1) < frame['tick'], 'repeated or unordered frame')
        require({r['side'] for r in frame['players']} == set(ends[key]), 'players differ from the labels')
        end = ends[key][frame['players'][0]['side']]
        # A finished game has no frame at its last tick. A truncated recording may have one.
        require(frame['tick'] < end['end_tick']+(end['reason'] == 'recording_truncated'), 'frame after the result')
        if key not in fixed:
            require(context['rules']['fingerprint'] == m['rule']['fingerprint'], 'frame played under other rules')
            require(all((p['controller']['version'], p['controller']['type']) in policies for p in context['players']),
                    'policy is missing from the manifest')
            outcome.check_clock(end, context['rules'])
            fixed[key] = context
        require(context == fixed[key], 'fixed context changes inside a match')
        last[key] = frame['tick']
        count[key] += 1
        yield frame
    require(all(count[k] == r['frames'] for k, r in known.items()), 'missing frames')


def verify(folder, *, staged=False):
    """Check hashes, every row, partitions and the separation of inputs from outcomes.

    A sealed package can only be checked by its writer, while still unpublished. Its summary has no outcomes.
    """
    folder = Path(folder)
    require(not staged or folder.name.startswith(PARTIAL), 'not a staging folder')
    m = manifest(folder)
    require(staged or m['seal'] is None, 'sealed package: its rows stay closed')
    ends = labels(folder, m)
    count = sum(1 for _ in frames(folder, m, ends, profile_of(m)))
    known = set(ends)
    for row in rows(folder, 'events', m['files']['events']):
        require(row['match_id'] in known and row['event'] in schema.EVENTS
                and row['window'][0] <= row['first_tick'] <= row['last_tick'] <= row['window'][1],
                'invalid event record')
    out = dict(package=m['package'], purpose=m['purpose'], seal=m['seal'], matches=len(known),
               families=len(m['families']), frames=count, splits=sorted({r['split'] for r in m['matches']}))
    if m['seal'] is None:
        outcomes = defaultdict(int)
        for pair in ends.values():
            for row in pair.values():
                outcomes[f'{row["outcome"]}/{row["reason"]}'] += 1
        out['outcomes'] = dict(sorted(outcomes.items()))
    return out


def compatible(folders):
    """Several packages used together must still be one clean partition of one experiment."""
    found = [manifest(f) for f in folders]
    require(found and len({digest([m[k] for k in ('schema', 'feature_schema', 'purpose', 'split_salt', 'engine',
                                                          'rule')])
                           for m in found}) == 1, 'packages from different experiments')
    check_matches([r for m in found for r in m['matches']], found[0]['split_salt'])
    return dict(packages=[m['package'] for m in found], matches=sum(len(m['matches']) for m in found))


def staging(output):
    output = Path(output).absolute()
    require(not os.path.lexists(output), 'the output already exists')
    output.parent.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(dir=output.parent, prefix=PARTIAL))


def publish(folder, output):
    """Move a verified staging folder to its final name, read-only. Never replaces a package."""
    folder, output = Path(folder), Path(output).absolute()
    require(not os.path.lexists(output), 'the output already exists')
    for path in folder.iterdir():
        path.chmod(0o444)
    folder.chmod(0o755)
    folder.rename(output)
    return output


def discard(folder):
    """Remove our own unpublished staging folder after a refusal."""
    folder = Path(folder)
    require(folder.name.startswith(PARTIAL), 'not a staging folder')
    shutil.rmtree(folder, ignore_errors=True)

"""One immutable directory per export: manifest.json, frames, labels and the audit-only event list.

Publishing never replaces anything. Reading always re-checks every hash and every row.
"""
from __future__ import annotations

from collections import defaultdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp

from training.loop.protocol import digest, encode, fingerprint, require
from training.loop.splits import check, partition

from . import schema

FILES = dict(frames='frames.jsonl.gz', labels='labels.jsonl.gz', events='events.jsonl.gz')
MANIFEST = 'manifest.json'
MANIFEST_KEYS = frozenset(('schema', 'feature_schema', 'feature_names', 'feature_units', 'windows_s', 'grid_size',
                           'grid_channels', 'grid_layout', 'purpose', 'split_salt', 'engine', 'rule', 'controller',
                           'producer', 'families', 'matches', 'files', 'package'))
MATCH_KEYS = frozenset(('match_id', 'family', 'split', 'seed', 'source', 'recording', 'session', 'world', 'opening',
                        'engine', 'intervened', 'frames', 'frame_weight', 'missed_minutes'))
PURPOSES = ('data', 'fixture')
OPPOSITE = dict(win='loss', loss='win', draw='draw', unresolved='unresolved', invalid='invalid')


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
        require(m['split'] in schema.SPLITS, 'sealed test partition')
        require(owners.setdefault(m['opening'], m['family']) == m['family'],
                'one opening under two families')


def _lines(path, rows):
    count, plain = 0, sha256()
    with path.open('xb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0, compresslevel=6) as f:
        for row in rows:
            line = encode(row)+b'\n'
            f.write(line)
            plain.update(line)
            count += 1
    return dict(records=count, bytes=path.stat().st_size, sha256=sha256(path.read_bytes()).hexdigest(),
                content_sha256=plain.hexdigest())


def write(folder, results, *, purpose, salt, engine, rule, controller):
    """Fill an empty staging folder from replay results. The caller publishes it afterwards."""
    folder = Path(folder)
    require(folder.is_dir() and not any(folder.iterdir()), 'staging folder is not empty')
    results = sorted(results, key=lambda r: r['match']['match_id'])
    matches = [dict(r['match'], frames=len(r['frames'])) for r in results]
    for m, w in zip(matches, weights(matches)):
        m['frame_weight'] = w
    check_matches(matches, salt)
    files = {name: dict(name=FILES[name], **_lines(folder/FILES[name], (row for r in results for row in r[name])))
             for name in FILES}
    families = sorted({(m['family'], m['split']) for m in matches})
    body = dict(schema=schema.SCHEMA, feature_schema=schema.FEATURE_SCHEMA, feature_names=list(schema.FEATURE_NAMES),
                feature_units=schema.UNITS, windows_s=list(schema.WINDOWS_S), grid_size=schema.GRID,
                grid_channels=list(schema.GRID_CHANNELS), grid_layout=['channel', 'row_y', 'column_x'],
                purpose=purpose, split_salt=salt, engine=engine, rule=rule, controller=controller,
                producer=producer(), families=[dict(family=f, split=s) for f, s in families],
                matches=matches, files=files)
    (folder/MANIFEST).write_bytes(encode(dict(body, package=digest(body)))+b'\n')
    return verify(folder)


def _strict(pairs):
    out = dict(pairs)
    require(len(out) == len(pairs), 'duplicate field')
    return out


def _parse(line):
    def constant(name):
        raise ValueError(f'{name} is not a number')
    return json.loads(line, object_pairs_hook=_strict, parse_constant=constant)


def manifest(folder):
    """The checked manifest alone. It proves nothing about the row files yet."""
    folder = Path(folder)
    require(folder.is_dir() and {p.name for p in folder.iterdir()} == {MANIFEST, *FILES.values()}
            and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()), 'unexpected package members')
    m = _parse((folder/MANIFEST).read_bytes())
    require(isinstance(m, dict) and set(m) == MANIFEST_KEYS, 'unknown manifest field')
    require(m['package'] == digest({k: v for k, v in m.items() if k != 'package'}), 'manifest digest mismatch')
    require(m['schema'] == schema.SCHEMA and m['feature_schema'] == schema.FEATURE_SCHEMA
            and m['feature_names'] == list(schema.FEATURE_NAMES) and m['grid_size'] == schema.GRID
            and m['grid_channels'] == list(schema.GRID_CHANNELS), 'another feature schema')
    require(m['purpose'] in PURPOSES and set(m['files']) == set(FILES)
            and all(m['files'][k]['name'] == v for k, v in FILES.items()), 'invalid manifest')
    for row in m['matches']:
        require(set(row) == MATCH_KEYS and all(fingerprint(row[k]) for k in (
            'match_id', 'recording', 'session', 'world', 'opening', 'engine')), 'invalid match record')
        require(row['source'] == ('sim' if m['purpose'] == 'data' else 'synthetic'), 'fixture and real data are mixed')
    check_matches(m['matches'], m['split_salt'])
    require(m['families'] == [dict(family=f, split=s) for f, s in sorted(
        {(r['family'], r['split']) for r in m['matches']})], 'family list differs from the matches')
    require([r['frame_weight'] for r in m['matches']] == weights(m['matches']), 'changed weights')
    return m


def rows(folder, name, record):
    """Stream one file whose bytes were compared with the manifest first."""
    path = Path(folder)/FILES[name]
    require(path.stat().st_size == record['bytes'] and
            sha256(path.read_bytes()).hexdigest() == record['sha256'], f'{name} file digest mismatch')
    count, plain = 0, sha256()
    with gzip.open(path, 'rb') as f:
        for line in f:
            count += 1
            plain.update(line)
            yield _parse(line)
    require(count == record['records'] and plain.hexdigest() == record['content_sha256'], f'{name} records changed')


def _labels(folder, m):
    known, out = {r['match_id']: r for r in m['matches']}, defaultdict(dict)
    for row in rows(folder, 'labels', m['files']['labels']):
        require(set(row) == schema.LABEL_KEYS and row['match_id'] in known and row['outcome'] in schema.OUTCOMES
                and isinstance(row['reason'], str) and type(row['end_tick']) is int, 'invalid label')
        require(row['perspective'] not in out[row['match_id']], 'duplicate label')
        out[row['match_id']][row['perspective']] = row
    require(set(out) == set(known), 'missing label')
    for pair in out.values():
        require(len(pair) == 2, 'need a label for each player')
        a, b = pair.values()
        require(b['outcome'] == OPPOSITE[a['outcome']] and all(a[k] == b[k] for k in ('end_tick', 'evidence')),
                'contradictory labels')
    return out


def verify(folder):
    """Check hashes, every row, partitions and the separation of inputs from outcomes."""
    m = manifest(folder)
    labels = _labels(folder, m)
    known, count, last = {r['match_id']: r for r in m['matches']}, defaultdict(int), {}
    for frame in rows(folder, 'frames', m['files']['frames']):
        schema.check_frame(frame)
        key = frame['match_id']
        require(key in known and all(frame[k] == known[key][k] for k in ('family', 'split')),
                'frame of an unknown game or partition')
        require(frame['split'] == partition(frame['family'], m['split_salt']), 'partition mismatch')
        require(last.get(key, -1) < frame['tick'], 'repeated or unordered frame')
        end = labels[key][frame['players'][0]['side']]
        # A finished game has no frame at its last tick. A truncated recording may have one.
        require(frame['tick'] < end['end_tick']+(end['reason'] == 'recording_truncated'), 'frame after the result')
        require({r['side'] for r in frame['players']} == set(labels[key]), 'players differ from the labels')
        last[key] = frame['tick']
        count[key] += 1
    require(all(count[k] == r['frames'] for k, r in known.items()), 'missing frames')
    for row in rows(folder, 'events', m['files']['events']):
        require(row['match_id'] in known and row['event'] in schema.EVENTS
                and row['window'][0] <= row['first_tick'] <= row['last_tick'] <= row['window'][1],
                'invalid event record')
    outcomes = defaultdict(int)
    for pair in labels.values():
        for row in pair.values():
            outcomes[f'{row["outcome"]}/{row["reason"]}'] += 1
    return dict(package=m['package'], purpose=m['purpose'], matches=len(known), families=len(m['families']),
                frames=sum(count.values()), splits=sorted({r['split'] for r in m['matches']}),
                outcomes=dict(sorted(outcomes.items())))


def compatible(folders):
    """Several packages used together must still be one clean partition of one experiment."""
    found = [manifest(f) for f in folders]
    require(found and len({digest([m[k] for k in ('feature_schema', 'purpose', 'split_salt', 'engine', 'rule')])
                           for m in found}) == 1, 'packages from different experiments')
    check_matches([r for m in found for r in m['matches']], found[0]['split_salt'])
    return dict(packages=[m['package'] for m in found], matches=sum(len(m['matches']) for m in found))


def staging(output):
    output = Path(output).absolute()
    require(not os.path.lexists(output), 'the output already exists')
    output.parent.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(dir=output.parent, prefix='.partial-'))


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
    require(folder.name.startswith('.partial-'), 'not a staging folder')
    shutil.rmtree(folder, ignore_errors=True)

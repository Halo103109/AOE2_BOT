"""Private offline study snapshots. No notebook execution, weight loading or uploads."""
import argparse
from base64 import b64encode
from collections import Counter
from hashlib import sha256
from html import unescape
from importlib import metadata
import io
import json
import os
from pathlib import Path, PureWindowsPath
import platform
import re
import shutil
import stat
import subprocess
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
FORMAT = 'aoe2-study-v1'
MEMBERS = 30000
MIB = 2**20
MAX_META = 12*MIB
MAX_FILE = 2048*MIB
MAX_TOTAL = 8192*MIB
# Explicit project data only. Do not scan profile folders or game installations.
LOCAL_DIRS = ('AoeBotLab', 'colab', 'farms', 'land', 'layouts', 'muster', 'offline', 'pending', 'receipt', 'recheck-raid',
              'recheck-raid2', 'workbench', 'zip-battle', 'teacher-source', 'sim-data', 'study-inputs')
VIEWER_DIRS = ('viewer', 'viewer-check')
VIEWER_RECORD = '<script type="application/json" id="record">'
VIEWER_SCRIPT = '</script>\n<script>'
VIEWER_END = '</script>\n</body>\n</html>'
MOBILE_FRAME = re.compile(
    r'<!doctype html><body style="margin:0;background:#[0-9a-fA-F]{6}">'
    r'<iframe width="[0-9]+" height="[0-9]+" style="border:0" srcdoc="([^"]+)"></iframe>')
BROWSER_TEMP = re.compile(
    r'(?:\.?playwright|chrome|chromium|edge|firefox|browser)[-_ .]'
    r'(?:profile|cache|tmp|temp|user[-_ ]data|chromiumdev_profile)(?:[-_ .].*)?', re.I)
LOCAL_FILES = ('teacher.json', 'duels.json', 'training.json', 'policy.json', 'order-labels.npz',
               'baseline_trial.json', 'baseline.dsl', 'pilot.dsl', 'pilot2.dsl', 'openings.json',
               'test-bo.dsl', 'freeze_studies.py', 'report_audit.py', 'check051.json', 'check052.json',
               'probe052.json', 'duel-056-pilot-v1.csv', 'native-056-field-plan.md', 'native-056-s0.json')
SUFFIXES = frozenset(('.json .jsonl .npz .npy .pt .pth .csv .tsv .md .zip .ipynb .py .ini .toml .yaml '
                      '.yml .dsl .whl .xlsx .parquet .safetensors .onnx .txt .lock .js .mjs .cjs '
                      '.ckpt .pkl .pickle .h5 .bin .gz .zst .ai .per .xs .lua').split())
INDEX = 'manifest.json'
SIM = 'sim'
SIM_PIN = 'experiments/simulator-source.json'


def safe_name(name):
    """Use the same unambiguous relative namespace on Windows and POSIX."""
    if (not isinstance(name, str) or not name or len(name) > 512
            or re.search(r'[\\:*?"<>|\x00-\x1f]', name)):
        raise ValueError('unsafe path')
    for part in name.split('/'):
        if (part in ('', '.', '..') or part.casefold() == '.git' or part.endswith((' ', '.'))
                or PureWindowsPath(part).is_reserved()):
            raise ValueError('invalid path component')
    return name


def label(name):
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
        raise ValueError('use a short ASCII study label')
    return safe_name(name)


def digest(value, length=64):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{%d}' % length, value):
        raise ValueError('bad digest')
    return value


def directory(root, name):
    path = root.resolve()
    for part in safe_name(name).split('/'):
        path /= part
        if not path.exists():
            path.mkdir()
        if linked(path) or not path.is_dir():
            raise ValueError('unexpected output directory')
    return path


def linked(path):
    s = path.lstat()
    return stat.S_ISLNK(s.st_mode) or bool(getattr(s, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def viewer_asset(path, *, snapshot):
    """Recognize our offline recording or its source assets. Never run or fetch page content."""
    template = snapshot and path.parts[-3:-1] == ('sim', 'viewer')
    if path.suffix.lower() == '.css' and not (template and path.name == 'viewer.css'):
        return False
    if path.stat().st_size > 65*MIB:  # sim.viewer limits frame data to 64 MiB.
        return False
    try:
        text = path.read_text(encoding='utf8').strip()
        if path.name == 'viewer.css':
            return (all(tag in text for tag in ('.shell{', '.observer', '#map', '.stage', '.transport', '.teams'))
                    and not re.search(r'@import|url\s*\(', text, re.I))
        if text.startswith('<!doctype html><body'):
            wrapped = MOBILE_FRAME.fullmatch(text)
            if not wrapped:
                return False
            text = unescape(wrapped[1]).strip()
        if (not text.startswith('<!doctype html>\n<html lang="zh-Hans">') or not text.endswith(VIEWER_END)
                or text.count('<script') != 2 or text.count('</script>') != 2):
            return False
        head, marker, tail = text.partition(VIEWER_RECORD)
        if (not marker or '<title>战局观察室 · AOE2 Sim</title>' not in head or '<svg id="map"' not in head
                or "default-src 'none'" not in head or "connect-src 'none'" not in head
                or re.search(r'<(?:iframe|link|img)\b|\bsrc\s*=', head, re.I)):
            return False
        payload, separator, script = tail.partition(VIEWER_SCRIPT)
        if not separator:
            return False
        script = script[:-len(VIEWER_END)]
        if template and path.name == 'page.html':
            return (payload == '__DATA__' and script == '__SCRIPT__' and '__STYLE__' in head
                    and "script-src 'sha256-__HASH__'" in head)
        checksum = b64encode(sha256(script.encode()).digest()).decode('ascii')
        return (payload.startswith('{"schema":"sim.viewer.v1","mode":') and '"frames":[' in payload
                and '<' not in payload and f"script-src 'sha256-{checksum}'" in head)
    except UnicodeError:
        return False


def local_files(root):
    """Collect only selected run artefacts under the ignored build directory."""
    build = root/'build'
    if not build.exists():
        return
    if linked(build):
        raise ValueError('build is a link')
    for name in sorted(build.iterdir()):
        if name.name in VIEWER_DIRS:
            # No descent into browser profiles, cached pages, screenshots or transient runs.
            if linked(name) or not name.is_dir():
                raise ValueError('invalid local viewer directory')
            for item in sorted(name.iterdir()):
                if item.suffix.lower() == '.html' and not linked(item) and item.is_file():
                    if viewer_asset(item, snapshot=False):
                        yield item
            continue
        if (name.name not in LOCAL_FILES + LOCAL_DIRS and
                not re.fullmatch(r'AOE2_BOT-[A-Za-z0-9_-]+\.zip', name.name)):
            continue
        todo = [name]
        while todo:
            item = todo.pop()
            if linked(item):
                raise ValueError('refusing link or reparse point in local data')
            if item.is_dir():
                if (item.name not in ('__pycache__', '.git', '.venv', 'node_modules')
                        and not (name.name == 'study-inputs' and BROWSER_TEMP.fullmatch(item.name))):
                    todo.extend(sorted(item.iterdir(), reverse=True))
            elif item.is_file():
                suffix = item.suffix.lower()
                if name.name == 'study-inputs' and suffix in ('.html', '.css'):
                    if viewer_asset(item, snapshot=True):
                        yield item
                elif suffix in SUFFIXES and (name.name != 'land' or suffix in ('.csv', '.json')):
                    yield item


def git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root)


def environment(root):
    # Names and versions only. No local URLs, environment variables or install paths.
    packages = {d.name: d.version for d in metadata.distributions() if d.name and d.version}
    return dict(python=platform.python_version(), implementation=platform.python_implementation(),
                system=platform.system(), architecture=platform.machine(),
                git=git(root, '--version').decode().strip(), packages=packages)


def capture_runtime(root, name):
    """Record the interpreter actually running this function, not the original Colab VM."""
    path = directory(root, 'build/study-inputs/'+label(name))/'environment.json'
    with path.open('xb') as out:
        out.write(encoded(environment(root)))
    return path


def space(folder, size):
    if size < 0 or size > MAX_TOTAL or shutil.disk_usage(folder).free < size + 64*MIB:
        raise ValueError('archive exceeds limits or available disk space')


def encoded(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+'\n').encode('utf8')


def transfer(src, size, dst=None):
    if not 0 <= size <= MAX_FILE:
        raise ValueError('invalid member size')
    h = sha256()
    remaining = size
    while remaining:
        block = src.read(min(MIB, remaining))
        if not block:
            raise ValueError('truncated file')
        remaining -= len(block)
        h.update(block)
        if dst is not None:
            dst.write(block)
    return h.hexdigest()


def fingerprint(stream):
    h = sha256()
    stream.seek(0)
    for block in iter(lambda: stream.read(MIB), b''):
        h.update(block)
    stream.seek(0)
    return h.hexdigest()


def validate_names(names):
    files, folders = set(), set()
    for path in names:
        key = safe_name(path).casefold()
        parts = key.split('/')
        if key in files or key in folders or any('/'.join(parts[:i]) in files for i in range(1, len(parts))):
            raise ValueError('duplicate member or name collision')
        folders.update('/'.join(parts[:i]) for i in range(1, len(parts)))
        files.add(key)


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError('duplicate JSON key')
    return data


def meta(z, name):
    if z.getinfo(name).file_size > MAX_META:
        raise ValueError('oversized metadata')
    return json.loads(z.read(name), object_pairs_hook=_unique)


def sim_record(sim, files):
    """Archives made before the gitlink layout carry no simulator record."""
    if sim is None or sim == dict(path='project/sim', source='tree', in_history_bundle=True):
        return
    try:
        if (set(sim) != {'path', 'source', 'commit', 'tree', 'in_history_bundle'} or sim['path'] != 'project/sim'
                or sim['source'] != 'gitlink' or sim['in_history_bundle'] is not False):
            raise ValueError
        digest(sim['commit'], 40), digest(sim['tree'], 40)
    except (ValueError, TypeError):
        raise ValueError('invalid simulator source record') from None
    if 'project/sim/world.py' not in files:
        raise ValueError('gitlinked simulator sources missing from archive')


def validate(z):
    """Verify the inventory and bytes before creating a single restored file."""
    entries = z.infolist()
    if (not entries or len(entries) > MEMBERS or INDEX not in z.namelist()
            or sum(e.file_size for e in entries) > MAX_TOTAL):
        raise ValueError('invalid archive size or missing index')
    validate_names(e.filename for e in entries)
    for e in entries:
        if (e.filename not in (INDEX, 'environment.json', 'history.bundle')
                and not e.filename.startswith(('project/', 'frozen/', 'notebooks/'))):
            raise ValueError('unknown archive location')
        if (e.orig_filename != e.filename or e.file_size > MAX_FILE or e.flag_bits & 1
                or e.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
                or stat.S_IFMT(e.external_attr >> 16) not in (0, stat.S_IFREG)):
            raise ValueError('unsupported archive entry')
    record = meta(z, INDEX)
    digest(record['revision'], 40)
    files = record['files']
    if (record['format'] != FORMAT or not isinstance(files, dict) or set(files) != set(z.namelist()) - {INDEX}
            or not {'history.bundle', 'environment.json', 'project/training/studies.json'} <= set(files)):
        raise ValueError('inconsistent archive index')
    sim_record(record.get('simulator'), files)
    for path, row in files.items():
        size = z.getinfo(path).file_size
        if size != row['bytes']:
            raise ValueError('size mismatch')
        with z.open(path) as stream:
            if transfer(stream, size) != digest(row['sha256']):
                raise ValueError('member digest mismatch')
    return record


def inspect_archive(archive, expected, destination=None):
    """Check an externally saved SHA-256. Restore only into a fresh, isolated directory."""
    if linked(archive) or not archive.is_file() or archive.stat().st_size > MAX_TOTAL + 64*MIB:
        raise ValueError('invalid archive path or size')
    with archive.open('rb') as raw:
        if fingerprint(raw) != digest(expected):
            raise ValueError('archive SHA-256 mismatch')
        with ZipFile(raw) as z:
            record = validate(z)
            report = summary(z, record, expected)
            if destination is not None:
                space(destination.parent, sum(i.file_size for i in z.infolist()))
                destination.mkdir(exist_ok=False)
                for entry in z.infolist():
                    name = entry.filename
                    parts = name.split('/')
                    parent = directory(destination, '/'.join(parts[:-1])) if len(parts) > 1 else destination
                    path = parent / parts[-1]
                    with z.open(entry) as src, path.open('xb') as dst:
                        transfer(src, entry.file_size, dst)
                    with path.open('rb') as saved:
                        if name == INDEX:
                            if saved.read() != z.read(name):
                                raise ValueError('index restore failed')
                        elif fingerprint(saved) != record['files'][name]['sha256']:
                            raise ValueError('restored digest mismatch')
            return report


PILOT = {'revision': '8902a2919a0ddca652313a7a73664b97f000fe34', 'id': 'raid-pilot',
         'files': {'training/raid_gpu.py': '88f65099fd1c37d4d0aa261029fe7581feba92fd0927b2bd4ec9da7d328f3d76'}}
PILOT_ZIP = '714a5fcf87c7a0bda23b88234f2ebf4babad50ed53f2dbee74eb36cad7a15da8'


def pinned(job):
    key = label(job['id'])
    rev = digest(job['revision'], 40)
    for name, expected in job['files'].items():
        if not safe_name(name).startswith(('experiments/', 'training/')):
            raise ValueError('unexpected study source')
        yield f'frozen/{key}/{name}', rev+':'+name, digest(expected)


def tree(root, revision, links=None):
    """Regular blobs only. Gitlinks go to links when given, else are skipped (old notebook commits)."""
    raw = git(root, 'ls-tree', '-rz', '--full-tree', revision)
    for entry in raw.split(b'\0'):
        if entry:
            item, name = entry.split(b'\t', 1)
            mode, obj, oid = item.decode('ascii').split()
            path = safe_name(name.decode('utf8'))
            if mode == '160000' and obj == 'commit':
                if links is not None:
                    links[path] = digest(oid, 40)
                continue
            if obj != 'blob' or mode not in ('100644', '100755'):
                raise ValueError(f'unhandled Git link or mode {mode} at {path}')
            yield path, digest(oid, 40)


def sim_git(repo, reason, *args):
    try:
        return subprocess.check_output(['git', *args], cwd=repo, stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        raise ValueError(reason) from None


def simulator(root, revision, entries, links):
    """Expand the one sim gitlink from the initialized local submodule. No fetch, no working-tree files."""
    if not links:
        return None  # Legacy layout: sim/ is ordinary blobs of the parent tree and of history.bundle.
    if set(links) != {SIM}:
        raise ValueError('unexpected Git link: '+', '.join(sorted(set(links) - {SIM})))
    commit = links[SIM]
    pins = dict(entries)
    if SIM_PIN not in pins:
        raise ValueError(f'sim gitlink without {SIM_PIN} at {revision}')
    try:
        pin = json.loads(git(root, 'cat-file', 'blob', pins[SIM_PIN]), object_pairs_hook=_unique)
        expected = digest(pin['sim_tree'], 40)
        package_commit = digest(pin['package_commit'], 40)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f'invalid {SIM_PIN}: {exc}') from None
    if package_commit != commit:
        raise ValueError(f'sim gitlink {commit} differs from package_commit {package_commit}')
    repo = root/SIM
    if linked(repo) or not repo.is_dir() or not (repo/'.git').exists() or linked(repo/'.git'):
        raise ValueError('sim submodule is not initialized as a local repository')
    top = sim_git(repo, 'sim is not a Git repository', 'rev-parse', '--show-toplevel')
    if Path(top).resolve() != repo.resolve():
        raise ValueError('sim submodule is not initialized as a local repository')
    gitdir = Path(sim_git(repo, 'sim Git directory unreadable', 'rev-parse', '--absolute-git-dir')).resolve()
    parents = [Path(git(root, 'rev-parse', '--absolute-git-dir').decode().strip()),
               (root/git(root, 'rev-parse', '--git-common-dir').decode().strip())]
    if gitdir not in {(repo/'.git').resolve(), *((p/'modules'/SIM).resolve() for p in parents)}:
        raise ValueError('sim Git directory lies outside the project')
    if sim_git(repo, 'sim HEAD unreadable', 'rev-parse', '--verify', 'HEAD^{commit}') != commit:
        raise ValueError(f'sim checkout differs from pinned commit {commit}')
    # CPython bytecode caches were not covered by the original package tree's ignore files.
    if sim_git(repo, 'sim status unreadable', 'status', '--porcelain', '--untracked-files=all',
               '--ignore-submodules=none', '--', '.', ':(exclude,glob)**/__pycache__/*.pyc'):
        raise ValueError('sim has uncommitted or untracked changes')
    actual = sim_git(repo, f'sim commit {commit} is not available locally', 'rev-parse', '--verify', commit+'^{tree}')
    if actual != expected:
        raise ValueError(f'sim tree {actual} differs from sim_tree {expected}')
    nested = {}
    files = list(tree(repo, commit, nested))
    if nested:
        raise ValueError('nested Git link inside sim: '+', '.join(sorted(nested)))
    if not {'__init__.py', 'world.py'} <= {name for name, _ in files}:
        raise ValueError('sim repository root must contain __init__.py and world.py')
    return dict(repo=repo, files=files, record=dict(path='project/sim', source='gitlink', commit=commit,
                                                    tree=expected, in_history_bundle=False))


def sources(root, revision):
    links = {}
    entries = list(tree(root, revision, links))
    return entries, simulator(root, revision, entries, links)


def git_sources(root, revision, jobs, entries):
    for filename, oid in entries:
        yield 'project/'+filename, oid, None
    for job in [PILOT, *jobs]:
        yield from pinned(job)
    seen = set()
    revisions = git(root, 'log', '--reverse', '--format=%H', revision, '--', '*.ipynb').decode().split()
    for rev in revisions:
        for path, oid in tree(root, rev):
            if path.endswith('.ipynb') and (path, oid) not in seen:
                seen.add((path, oid))
                yield f'notebooks/{rev}/{path}', oid, None


def read_blobs(repo, items, add):
    # Batch blob reads avoid executing repository code and preserve the original Git bytes.
    with subprocess.Popen(['git', 'cat-file', '--batch'], cwd=repo,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            for name, obj, expected in items:
                proc.stdin.write((obj+'\n').encode('utf8'))
                proc.stdin.flush()
                header = proc.stdout.readline().split()
                if len(header) != 3 or header[1] != b'blob':
                    raise ValueError(f'missing Git blob for {name}, check local history')
                add(name, proc.stdout, int(header[-1]), expected)
                if proc.stdout.read(1) != b'\n':
                    raise ValueError('truncated Git response')
            proc.stdin.close()
            if proc.wait():
                raise ValueError('Git read failed')
        finally:
            if proc.poll() is None:
                proc.kill()


def package(root, output, revision, bundle):
    jobs = json.loads(git(root, 'show', revision+':training/studies.json'))
    entries, sim = sources(root, revision)  # Check the simulator pin before writing anything.
    local = list(local_files(root))
    files = {}
    total = 0
    with ZipFile(output, 'x', compression=ZIP_DEFLATED, compresslevel=5) as z:
        def add(name, src, size, expected=None):
            nonlocal total
            total += size
            if name in files or len(files)+2 > MEMBERS or total > MAX_TOTAL - MAX_META:
                raise ValueError('duplicate file or archive too large')
            space(output.parent, size + MAX_META)
            with z.open(safe_name(name), 'w', force_zip64=True) as dst:
                stamp = transfer(src, size, dst)
            if expected and stamp != expected:
                raise ValueError('frozen source differs from study manifest')
            files[name] = dict(bytes=size, sha256=stamp)

        runtime = encoded(environment(root))
        add('environment.json', io.BytesIO(runtime), len(runtime))
        read_blobs(root, git_sources(root, revision, jobs, entries), add)
        if sim:
            read_blobs(sim['repo'], (('project/sim/'+name, oid, None) for name, oid in sim['files']), add)
        for item in [bundle, *local]:
            name = 'history.bundle' if item == bundle else 'project/'+item.relative_to(root).as_posix()
            initial = item.stat()
            with item.open('rb') as src:
                add(name, src, initial.st_size)
                if src.read(1) or initial.st_mtime_ns != item.stat().st_mtime_ns:
                    raise ValueError('local data changed while reading')
        # history.bundle holds parent commits only. A gitlinked simulator is present as project/sim files.
        pin = sim['record'] if sim else dict(path='project/sim', source='tree', in_history_bundle=True)
        record = encoded(dict(format=FORMAT, revision=revision, files=files, simulator=pin))
        if len(record) > MAX_META:
            raise ValueError('oversized archive metadata')
        z.writestr(INDEX, record)


def summary(z, record, archive_sha256):
    """Only structural counts, public study IDs, revisions and digests leave the private archive."""
    files = record['files']

    def stamp(path):
        return files.get(path, {}).get('sha256')

    def count(prefix, suffix=''):
        return sum(k.startswith(prefix) and k.endswith(suffix) for k in files)

    jobs = meta(z, 'project/training/studies.json')
    runs = meta(z, 'project/experiments/colab-runs.json')
    studies = []
    for job in [PILOT, *jobs]:
        for name, _, expected in pinned(job):
            if stamp(name) != expected:
                raise ValueError('missing or invalid frozen source')
        sid = job['id']
        indexed = runs.get(sid)
        if sid == PILOT['id']:
            expected = PILOT_ZIP
            actual = stamp('project/build/colab/aoe2-raid-20261219-183047.zip')
        else:
            expected = digest(indexed['archive_sha256']) if indexed else None
            if indexed and indexed['revision'] != job['revision']:
                raise ValueError('archive provenance differs from pinned revision')
            actual = stamp('project/build/colab/'+sid+'.zip')
        match = 'missing' if not actual else 'unindexed' if not expected else (
            'matched' if expected == actual else 'mismatch')
        studies.append(dict(id=sid, revision=job['revision'], inputs=len(job['files']),
                            seeds=len(job['seeds']) if job is not PILOT else 1,
                            expected_sha256=expected, local_sha256=actual, archive=match))

    local = 'project/build/'
    # The second one-seed raid experiment has no published archive hash. Keep its observed hash.
    known = {k: stamp(local+v) for k, v in {
        'replication_zip': 'colab/aoe2-raid-v1-20261220.zip',
        'weak_labels': 'teacher.json', 'duels': 'duels.json',
        'campaign_input': 'training.json', 'order_labels': 'order-labels.npz'}.items()}
    book_history = [dict(revision=digest(name.split('/')[1], 40), sha256=stamp(name))
                    for name in files if name.startswith('notebooks/')]
    grouped = Counter(Path(k).suffix for k in files if k.startswith(local))
    teachers = 'project/experiments/teachers/sources.json'
    provenance = dict(index=stamp(teachers))
    if stamp(teachers):
        sources = meta(z, teachers)
        if known['weak_labels']:
            weak = meta(z, local+'teacher.json')
            provenance['labels_match_origin'] = (
                digest(weak['sha256']) == digest(sources['official']['files']['ai/Promisory/units.per']))
            provenance['static_labels'] = len(weak['labels'])
        for release, folder in (('alpha', 'strategy-builder-1.0'), ('snapshot', 'strategy-builder')):
            planned = sources['builder'][release]['files']
            prefix = local+'teacher-source/'+folder+'/'
            actual = [stamp(prefix+k) for k in planned]
            matched = sum(stamp(prefix+k) == digest(h) for k, h in planned.items())
            provenance[release] = dict(expected=len(planned), matched=matched,
                                       missing=actual.count(None), mismatched=len(planned)-matched-actual.count(None))
    source = 'project/experiments/sim-data/sources.json'
    checks = 'project/experiments/sim-data/verification.json'
    rules = dict(index=stamp(source), verification=stamp(checks), rules=stamp(local+'sim-data/rules.json'))
    if stamp(source) and stamp(checks):
        parser = meta(z, source)['parser']
        rules['parser'] = stamp(local+'sim-data/wheels/'+safe_name(parser['wheel']))
        rules['parser_matches'] = rules['parser'] == digest(parser['sha256'])
        rules['rules_match'] = rules['rules'] == digest(meta(z, checks)['rules_sha256'])
    return dict(format=FORMAT, revision=record['revision'], archive_sha256=archive_sha256,
                history_sha256=stamp('history.bundle'), runtime_sha256=stamp('environment.json'),
                simulator_source=record.get('simulator'),
                teachers=provenance, rules=rules,
                payload_files=len(files), payload_bytes=sum(row['bytes'] for row in files.values()),
                tracked=dict(training=count('project/training/'), data=count('project/experiments/'),
                             ipynb=count('project/', '.ipynb')-count(local, '.ipynb'),
                             candidates=count('project/candidates/'), simulator=count('project/sim/')),
                local=dict(files=count(local), colab_zip=count(local+'colab/', '.zip'),
                           ipynb=grouped['.ipynb'], npz=grouped['.npz'],
                           land_csv=count(local+'land/', '.csv'), land_reports=count(local+'land/', '.json'),
                           viewer_html=sum(count(local+d+'/', '.html') for d in VIEWER_DIRS),
                           study_html=count(local+'study-inputs/', '.html'),
                           study_css=count(local+'study-inputs/', '.css'),
                           study_inputs=count(local+'study-inputs/'),
                           teacher_materials=count(local+'teacher-source/'), rules=count(local+'sim-data/')),
                known_inputs=known, frozen_files=count('frozen/'), studies=studies, notebook_history=book_history)


def snapshot(root, name):
    """Pin HEAD. Publish the file by exclusive hard link only after verification."""
    archive_dir = directory(root, 'build/archive-local')
    out = archive_dir/(label(name)+'.zip')
    if out.exists():
        raise FileExistsError('archive already exists, choose a new name')
    if git(root, 'rev-parse', '--is-shallow-repository').strip() != b'false':
        raise ValueError('full Git history required for a portable backup')
    revision = digest(git(root, 'rev-parse', 'HEAD').decode().strip(), 40)
    space(archive_dir, 0)
    with TemporaryDirectory(dir=archive_dir) as tmp:
        bundle = Path(tmp)/'history.bundle'
        git(root, 'bundle', 'create', str(bundle), 'HEAD')
        git(root, 'bundle', 'verify', str(bundle))
        if git(root, 'bundle', 'list-heads', str(bundle)).decode().split() != [revision, 'HEAD']:
            raise ValueError('HEAD changed during backup')
        work = Path(tmp)/'study.zip'
        package(root, work, revision, bundle)
        with work.open('rb') as src:
            report = inspect_archive(work, fingerprint(src))
        os.link(work, out)
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest='command', required=True)
    cmds.add_parser('runtime').add_argument('name', type=label)
    make = cmds.add_parser('create')
    make.add_argument('name', type=label)
    make.add_argument('--index', action='store_true', help='save a new privacy-filtered JSON report')
    for command in ('verify', 'restore'):
        sub = cmds.add_parser(command)
        sub.add_argument('name', type=label)
        sub.add_argument('--sha256', type=digest, required=True)
        if command == 'restore':
            sub.add_argument('destination', type=label)
    args = cli.parse_args(argv)
    try:
        if args.command == 'runtime':
            print(capture_runtime(ROOT, args.name).relative_to(ROOT))
            return
        if args.command == 'create':
            if args.index:
                path = directory(ROOT, 'experiments/archive')/(args.name+'.json')
                if path.exists():
                    cli.error('index already exists')
            report = snapshot(ROOT, args.name)
            if args.index:
                with path.open('xb') as stream:
                    stream.write(encoded(report))
        else:
            dest = None
            if args.command == 'restore':
                dest = directory(ROOT, 'build/archive-restore')/args.destination
            path = directory(ROOT, 'build/archive-local')/(args.name+'.zip')
            report = inspect_archive(path, args.sha256, dest)
        print(json.dumps(report, indent=2, sort_keys=True))
    except (OSError, BadZipFile, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()

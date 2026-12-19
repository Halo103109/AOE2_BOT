"""Check a ZIP with a pinned external AoE2 AI Parser checkout, isolated from the game."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

REVISION = '3dfa2583b7c2ec36b85ccb421ebd0abe9ff276ba'
ENTRY = ('import sys, runpy; sys.path.insert(0, sys.argv.pop(1)); '
         'runpy.run_module("aoe2_ai_lab", run_name="__main__")')
FORMAT = re.compile(r'resources/_common/ai/(AB-[a-zA-Z0-9-]{1,32})\.(ai|per)')


def unpack(archive, root):
    """Materialize only verified flat pairs. Reject aliases and unsafe ZIP members."""
    pairs = {}
    with ZipFile(archive) as z:
        if not 2 <= len(z.infolist()) <= 64:
            raise ValueError('unexpected file count')
        for row in z.infolist():
            match = FORMAT.fullmatch(row.filename)
            if match is None or row.file_size > 1024**2:
                raise ValueError('unexpected entry')
            name, suffix = match.groups()
            key = name.lower()
            seen = pairs.setdefault(key, dict(name=name))
            if suffix in seen or name != seen['name']:
                raise ValueError('duplicate or ambiguous entry')
            data = z.read(row)
            if (suffix == 'ai' and data) or (suffix == 'per' and (not data or not data.isascii())):
                raise ValueError('invalid payload')
            seen[suffix] = sha256(data).hexdigest()
            (root/(name+'.'+suffix)).write_bytes(data)
    if not all(len(v)==3 for v in pairs.values()):
        raise ValueError('unpaired scripts')
    return sorted(v['name'] for v in pairs.values())


def audit(repo, archive, python):
    repo = repo.resolve()
    rev = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    if rev != REVISION or subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo):
        raise ValueError('use a clean checkout at '+REVISION)
    interpreter = subprocess.check_output(
        [str(python), '-I', '-B', '-c', 'import sys; print(sys.version.split()[0])'], text=True).strip()
    if tuple(map(int, interpreter.split('.')[:2])) < (3, 12):
        raise ValueError('the reference tool specifies Python 3.12 or newer')
    with TemporaryDirectory() as tmp:
        root = Path(tmp)/'ai'
        root.mkdir()
        expected = unpack(archive, root)
        output = Path(tmp)/'lint.json'
        result = subprocess.run([str(python), '-I', '-B', '-c', ENTRY, str(repo/'src'),
                                 'lint-package', str(root), '--profile', 'default', '--fail-level', 'warning',
                                 '--fail-confidence', 'conditional', '--json', '--output', str(output)],
                                cwd=tmp, timeout=360)
        if not output.is_file():
            raise RuntimeError('no reference output')
        data = json.loads(output.read_text(encoding='utf8'))
        total = data['totals']
        actual = sorted(Path(r['ai_path']).stem for r in data['roots'])
        if (result.returncode or data['failed'] or data['suppressed_codes'] or total['finding_count']
                or total['integrity_code_counts'] or expected != actual
                or data['root_count'] != len(expected) or total['reachable_file_count'] != len(expected)):
            print(data['finding_groups'][:2], file=sys.stderr)
            raise ValueError('package check failed')
        return dict(archive=archive.name, sha256=sha256(archive.read_bytes()).hexdigest(),
                    revision=REVISION, python=interpreter, roots=actual, totals=total,
                    profile=data['profile'], fail_level=data['fail_level'],
                    fail_confidence=data['fail_confidence'], suppressed=data['suppressed_codes'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('archives', type=Path, nargs='+')
    parser.add_argument('--python', type=Path, default=Path(sys.executable))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    payload = [audit(args.repo, archive, args.python.resolve()) for archive in args.archives]
    text = json.dumps(payload, indent=2, allow_nan=False)+'\n'
    if args.output:
        args.output.write_text(text, encoding='utf8', newline='\n')
    print(text)

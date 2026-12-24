"""Review replay evidence from the separate, pinned AOE2_sim main checkout.

This is a referee-side, read-only adapter, not an admission or fitting stage.
The old BOT sim gitlink/imports are deliberately untouched. The only encoder
input is an actual selected, replayed seat View and the public reference rules.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha1
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .protocol import digest, fingerprint
from .splits import check, partition

PROJECT = Path(__file__).resolve().parents[2]
ENGINE_REVISION = '85603a49bb15dc2f064d8cf0ac08411e06da7a9e'
ENGINE_TREE = '167ab36cd9734c74075b1faeb9fd6916911877da'
ENGINE_KERNEL = '4b02ecdb6e7f39f1cac0aac1f2b7c097bc9765d3279b22abbb3c270cba2841a9'
PUBLIC_RULES = 'f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4'
PLAYED_HISTORY_VERSION = 2
REQUEST = 'ab.loop.sim-evidence-request.v1'
REPORT = 'ab.loop.sim-evidence-review.v1'
ORIGIN_FIELDS = {'controller', 'input', 'assists', 'approximations', 'diagnostic'}
ITEM_FIELDS = {'archive', 'evidence', 'family', 'origins', 'seat', 'tick'}
MAX_ITEMS = 32


class Refused(ValueError):
    def __init__(self, reason, status='INVALID', *, replay_verified=False):
        super().__init__(reason)
        self.reason, self.status = reason, status
        self.replay_verified = replay_verified


def need(ok, reason, status='INVALID', *, replay_verified=False):
    if not ok:
        raise Refused(reason, status, replay_verified=replay_verified)


def _nonempty(value):
    return type(value) is str and bool(value.strip()) and '\0' not in value


def _origins(raw):
    need(type(raw) is dict, 'trusted_origins_missing', 'BLOCKED')
    for seat, row in raw.items():
        need(type(seat) is str and seat.isascii() and seat.isdecimal() and
             str(int(seat)) == seat and 1 <= int(seat) <= 8, 'invalid_origin_seat')
        need(type(row) is dict and set(row) == ORIGIN_FIELDS
             and fingerprint(row['controller']) and row['input'] in ('seat-view', 'referee')
             and type(row['diagnostic']) is bool
             and all(type(row[k]) is list and all(type(x) is str for x in row[k])
                     for k in ('assists', 'approximations')), 'invalid_origin_declaration')
    return raw


def _request(raw, base):
    """The caller is the trusted host, not the archive/export being inspected."""
    need(type(raw) is dict and set(raw) == {'schema', 'salt', 'fork', 'items'}
         and raw['schema'] == REQUEST, 'invalid_host_request')
    need(_nonempty(raw['salt']) and type(raw['fork']) is bool
         and type(raw['items']) is list and 1 <= len(raw['items']) <= MAX_ITEMS,
         'invalid_host_request')
    items = []
    for item in raw['items']:
        need(type(item) is dict, 'invalid_host_item')
        need(_nonempty(item.get('family')), 'trusted_family_missing', 'BLOCKED')
        need('origins' in item, 'trusted_origins_missing', 'BLOCKED')
        need(set(item) == ITEM_FIELDS, 'invalid_host_item')
        need(type(item['seat']) is int and 1 <= item['seat'] <= 8
             and type(item['tick']) is int and item['tick'] >= 0, 'invalid_selection')
        need(all(_nonempty(item[k]) for k in ('archive', 'evidence')), 'invalid_path')
        resolved = {k: str((base / item[k]).absolute()) for k in ('archive', 'evidence')}
        items.append(dict(item, origins=_origins(item['origins']), **resolved))
    return dict(raw, items=items)


def _inspection_environment(ambient):
    """Don't let the caller's Git environment select another repo/config/ref."""
    # These two variables affect presentation/interaction only; discard both.
    # Every other inherited Git override is explicitly outside our contract.
    need(not any(k.upper().startswith('GIT_') and
                 k.upper() not in ('GIT_PAGER', 'GIT_TERMINAL_PROMPT') for k in ambient),
         'verifier_git_environment_override', 'BLOCKED')
    keep = {'PATH', 'SYSTEMROOT', 'WINDIR', 'PATHEXT'}
    env = {k: v for k, v in ambient.items() if k.upper() in keep}
    # Never load personal/system Git config, credentials, or inherited Git
    # inspection settings. No lazy fetch, network prompt, pager or index lock.
    env.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_SYSTEM=os.devnull,
               GIT_CONFIG_GLOBAL=os.devnull, GIT_NO_REPLACE_OBJECTS='1',
               GIT_NO_LAZY_FETCH='1', GIT_TERMINAL_PROMPT='0',
               GIT_OPTIONAL_LOCKS='0', LC_ALL='C')
    return env


def _under(path, root):
    return path == root or root in path.parents


def _direct(path, *, directory=False):
    return (not path.is_symlink() and path.resolve(strict=True) == path and
            (path.is_dir() if directory else path.is_file()))


def _present(path):
    # Includes dangling symlinks, which must not be treated as absent.
    return os.path.lexists(path)


def _walk_error(exc):
    raise exc


def _git_layout(root):
    gitdir = root / '.git'
    # A plain dedicated clone, not a linked worktree/gitfile or other shared
    # Git directory. Metadata must not redirect reads outside this checkout.
    need(_direct(gitdir, directory=True), 'verifier_git_layout_unsupported', 'BLOCKED')
    for name in ('commondir', 'gitdir', 'config.worktree', 'info/grafts',
                 'objects/info/alternates', 'objects/info/http-alternates', 'refs/replace'):
        need(not _present(gitdir / name), 'verifier_git_metadata_override', 'BLOCKED')
    for name in ('config', 'HEAD', 'index', 'packed-refs', 'shallow'):
        path = gitdir / name
        if name in ('config', 'HEAD', 'index') or _present(path):
            need(_direct(path), 'verifier_git_layout_unsupported', 'BLOCKED')
    # Inspect metadata names/types only for these Git-owned directories.
    # No credentials, hooks, logs or arbitrary global config are read.
    for name in ('objects', 'refs', 'info'):
        top = gitdir / name
        need(_direct(top, directory=True), 'verifier_git_layout_unsupported', 'BLOCKED')
        for directory, subdirs, files in os.walk(top, followlinks=False, onerror=_walk_error):
            parent = Path(directory)
            need(all(_direct(parent / p, directory=True) for p in subdirs)
                 and all(_direct(parent / p) for p in files)
                 and not any(p.endswith('.promisor') for p in files),
                 'verifier_git_metadata_override', 'BLOCKED')
    return gitdir


# A plain clone's local metadata; these entries cannot redirect Git's work
# tree/object store or execute an inspection hook. Unknown config is refused,
# not silently inherited. Remote addresses are never read/printed by us.
LOCAL_CORE = frozenset('core.' + k for k in (
    'repositoryformatversion', 'filemode', 'bare', 'logallrefupdates', 'ignorecase',
    'symlinks', 'autocrlf', 'eol', 'precomposeunicode', 'protectntfs', 'protecthfs'))
LOCAL_REMOTE = frozenset('remote.origin.' + k for k in ('url', 'fetch', 'tagopt'))


def _local_config_names(raw):
    names = [k.decode('utf-8') for k in raw.split(b'\0') if k]
    need(all(k in LOCAL_CORE or k in LOCAL_REMOTE or
             (k.startswith('branch.') and k.endswith(('.remote', '.merge'))) for k in names)
         and len([k for k in names if k in LOCAL_CORE]) ==
         len({k for k in names if k in LOCAL_CORE}),
         'verifier_git_config_override', 'BLOCKED')


class _GitInspection:
    def __init__(self, root):
        self.root = root
        self.env = _inspection_environment(os.environ)
        # Resolve the installed host Git once; never search the inspected
        # checkout or launch a PATH-relative executable from its worktree.
        path = next((v for k, v in self.env.items() if k.upper() == 'PATH'), '')
        search = []
        for value in path.split(os.pathsep):
            folder = Path(value)
            if folder.is_absolute() and not _under(folder.resolve(), root) and not _under(
                    folder.resolve(), PROJECT):
                search.append(value)
        need(bool(search), 'verifier_git_executable_unavailable', 'BLOCKED')
        search_path = os.pathsep.join(search)
        self.env = {k: v for k, v in self.env.items() if k.upper() != 'PATH'}
        self.env['PATH'] = search_path
        executable = shutil.which('git', path=search_path)
        need(executable is not None, 'verifier_git_executable_unavailable', 'BLOCKED')
        self.executable = Path(executable).resolve(strict=True)
        need(self.executable.is_file() and not _under(self.executable, root)
             and not _under(self.executable, PROJECT), 'verifier_git_executable_untrusted', 'BLOCKED')
        self.gitdir = _git_layout(root)
        self.prefix = [str(self.executable), '--no-pager', '--no-replace-objects',
                       '--no-optional-locks', '-c', 'core.fsmonitor=false']
        # Inspect only the explicit local config file, with includes disabled,
        # before any command that uses the repository. Read keys, then only
        # the two harmless values that determine the repository format.
        _local_config_names(self.config('--name-only', '--null', '--list'))
        need(self.config('--get', 'core.repositoryformatversion').strip() == b'0'
             and self.config('--type=bool', '--get', 'core.bare').strip() == b'false',
             'verifier_git_format_unsupported', 'BLOCKED')

    def _run(self, argv, cwd):
        return subprocess.check_output(argv, cwd=cwd, env=self.env,
                                       stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)

    def config(self, *args):
        return self._run([*self.prefix, 'config', '--file', str(self.gitdir / 'config'),
                          '--no-includes', *args], self.executable.parent)

    def call(self, *args):
        # Bind to the validated repo and worktree explicitly (in addition to
        # rejecting every inherited Git override).
        return self._run([*self.prefix, '--git-dir=' + str(self.gitdir),
                          '--work-tree=' + str(self.root), *args], self.root)


def _no_replacements(git):
    # Includes packed refs, not just the loose refs directory checked above.
    need(not git.call('for-each-ref', '--format=%(refname)', 'refs/replace/').strip(),
         'verifier_git_replacements_present', 'BLOCKED')


def _object_id(kind, data):
    return sha1(f'{kind} {len(data)}\0'.encode('ascii') + data).hexdigest()


def _pinned_tree(git, revision=None, tree=None):
    revision, tree = revision or ENGINE_REVISION, tree or ENGINE_TREE
    # Verify the actual commit and each tree object's bytes, without a
    # replacement mapping, rather than relying on an object name alone.
    commit = git.call('cat-file', 'commit', revision)
    need(_object_id('commit', commit) == revision
         and commit.split(b'\n', 1)[0] == b'tree ' + tree.encode('ascii'),
         'verifier_commit_object_mismatch', 'BLOCKED')
    listing = git.call('ls-tree', '-r', '-t', '-z', '--full-tree', tree)
    trees, files = {'': tree}, {}
    for row in listing.split(b'\0'):
        if not row:
            continue
        header, name = row.split(b'\t', 1)
        mode, kind, oid = header.decode('ascii').split()
        name = name.decode('utf-8')
        need(all(part and part not in ('.', '..') and part.casefold() != '.git'
                 and '\\' not in part and ':' not in part for part in name.split('/'))
             and name not in trees and name not in files, 'verifier_tree_path_invalid', 'BLOCKED')
        if kind == 'tree' and mode == '040000':
            trees[name] = oid
        else:
            need(kind == 'blob' and mode in ('100644', '100755'),
                 'verifier_tree_entry_unsupported', 'BLOCKED')
            files[name] = (mode, oid)
    for oid in set(trees.values()):
        data = git.call('cat-file', 'tree', oid)
        need(_object_id('tree', data) == oid, 'verifier_tree_object_mismatch', 'BLOCKED')
    need(bool(files), 'verifier_tree_empty', 'BLOCKED')
    return trees, files


def _worktree(root, trees, files):
    # Check directory entries before reading any file contents. Reject extra
    # names (including ignored files and empty directories), links, missing or
    # case-changed paths. Only known pinned files are subsequently hashed.
    found_dirs, found_files = {''}, set()
    for directory, subdirs, names in os.walk(root, followlinks=False, onerror=_walk_error):
        parent = Path(directory)
        if parent == root and '.git' in subdirs:
            subdirs.remove('.git')
        for name in subdirs:
            path = parent / name
            relative = path.relative_to(root).as_posix()
            need(relative in trees and _direct(path, directory=True),
                 'verifier_worktree_path_mismatch', 'BLOCKED')
            found_dirs.add(relative)
        for name in names:
            path = parent / name
            relative = path.relative_to(root).as_posix()
            need(relative in files and _direct(path),
                 'verifier_worktree_path_mismatch', 'BLOCKED')
            found_files.add(relative)
    need(found_dirs == set(trees) and found_files == set(files),
         'verifier_worktree_path_mismatch', 'BLOCKED')
    for name, (_, oid) in files.items():
        raw = (root / name).read_bytes()
        if _object_id('blob', raw) == oid:
            continue
        # Git's standard CRLF checkout is permitted only for UTF-8 text; no
        # line-ending normalization of binary files.
        need(b'\0' not in raw and b'\r\n' in raw, 'verifier_worktree_content_mismatch', 'BLOCKED')
        try:
            raw.decode('utf-8')
        except UnicodeError:
            raise Refused('verifier_worktree_content_mismatch', 'BLOCKED') from None
        need(_object_id('blob', raw.replace(b'\r\n', b'\n')) == oid,
             'verifier_worktree_content_mismatch', 'BLOCKED')


def _index(git, files):
    expected = {f'{mode} {oid} 0\t{name}'.encode('utf-8') for name, (mode, oid) in files.items()}
    rows = git.call('ls-files', '--stage', '-z').split(b'\0')
    need(len(rows) == len(expected) + 1 and set(rows[:-1]) == expected and rows[-1] == b'',
         'verifier_index_mismatch', 'BLOCKED')
    flags = git.call('ls-files', '-v', '-z').split(b'\0')
    need(len(flags) == len(files) + 1 and set(flags[:-1]) ==
         {b'H ' + name.encode('utf-8') for name in files} and flags[-1] == b'',
         'verifier_index_override', 'BLOCKED')


def _engine(root, revision=None, tree=None):
    """Do not execute a verifier chosen by a file, a branch name, or PYTHONPATH.

    This review only ever uses the default pin. engines.py checks other named versions.
    """
    revision, tree = revision or ENGINE_REVISION, tree or ENGINE_TREE
    try:
        root = Path(os.path.abspath(root))
        need(_direct(root, directory=True), 'verifier_root_redirected', 'BLOCKED')
        git = _GitInspection(root)
        need(Path(git.call('rev-parse', '--show-toplevel').decode().strip()).resolve() == root
             and Path(git.call('rev-parse', '--absolute-git-dir').decode().strip()).resolve()
             == git.gitdir
             and Path(git.call('rev-parse', '--path-format=absolute',
                               '--git-common-dir').decode().strip()).resolve() == git.gitdir,
             'engine_not_checkout_root', 'BLOCKED')
        _no_replacements(git)
        need(git.call('rev-parse', 'HEAD').decode().strip() == revision
             and git.call('rev-parse', 'HEAD^{tree}').decode().strip() == tree,
             'verifier_revision_mismatch', 'BLOCKED')
        trees, files = _pinned_tree(git, revision, tree)
        _worktree(root, trees, files)
        _index(git, files)
        # Check usual Git dirtiness as well, after independently verifying all
        # paths/content (including tracked attributes) and the exact index.
        need(not git.call('status', '--porcelain=v1', '-z', '--untracked-files=all',
                          '--ignored=matching'), 'verifier_checkout_not_pristine', 'BLOCKED')
        return root
    except (OSError, subprocess.SubprocessError, UnicodeError, ValueError, RuntimeError) as exc:
        if isinstance(exc, Refused):
            raise
        raise Refused('verifier_checkout_unavailable', 'BLOCKED') from None


def _regular(path, *, directory=False):
    p = Path(path)
    need(p.exists(), 'evidence_directory_missing' if directory else 'archive_or_evidence_missing', 'BLOCKED')
    need(p.resolve(strict=True) == p and (p.is_dir() if directory else p.is_file()),
         'foreign_or_redirected_path')
    return p


def _failure(reason, status='INVALID', *, replay_verified=False):
    return dict(schema=REPORT, status=status, reason=reason, replay_verified=replay_verified,
                training_eligible=False, legal_menu=None, labels_generated=False,
                dataset_generated=False, engine_revision=ENGINE_REVISION, engine_tree=ENGINE_TREE,
                required_played_history_version=PLAYED_HISTORY_VERSION, items=[])


@dataclass(frozen=True)
class Review:
    # The report is a referee document. Never supply it to a model.
    report: dict
    # A separate diagnostic, actual single-View encoding; not sample rows.
    frames: tuple


def review(engine, request, *, base=None, timeout=180):
    """Return the audit report and separate single-View observation probes.

    An explicit trusted host supplies family/origins and selected seat/tick.
    A mismatch, missing origin, weak provenance or invalid selection produces
    no observation probes. No function here constructs a legal menu or labels.
    """
    try:
        body = _request(request, Path.cwd() if base is None else Path(base).absolute())
        root = _engine(engine)
        # -I excludes inherited PYTHONPATH; -S excludes site/custom startup;
        # -B avoids writing bytecode into the verified checkout. New engine
        # tools stay first, BOT training modules second, in a separate process.
        bootstrap = (
            "import sys; from pathlib import Path; "
            "engine, bot = sys.argv[1:3]; "
            "sys.path[:0] = [engine, bot]; "
            "from training.loop import sim_evidence; "
            "assert Path(sim_evidence.__file__).resolve() == Path(bot)/'training/loop/sim_evidence.py'; "
            "sim_evidence._worker(Path(engine))"
        )
        result = subprocess.run(
            [sys.executable, '-I', '-S', '-B', '-c', bootstrap, str(root), str(PROJECT)],
            cwd=root, input=json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8'),
            capture_output=True, timeout=timeout, check=False)
        need(result.returncode == 0, 'verifier_process_failed', 'BLOCKED')
        reply = json.loads(result.stdout)
        need(type(reply) is dict and set(reply) == {'report', 'frames'}, 'invalid_verifier_reply')
        report, frames = reply['report'], reply['frames']
        need(type(report) is dict and report.get('schema') == REPORT
             and report.get('engine_revision') == ENGINE_REVISION
             and report.get('engine_tree') == ENGINE_TREE
             and report.get('required_played_history_version') == PLAYED_HISTORY_VERSION
             and report.get('status') in ('MATCH', 'MISMATCH', 'INVALID', 'REFUSED', 'BLOCKED')
             and type(report.get('replay_verified')) is bool
             and report.get('training_eligible') is False and report.get('legal_menu') is None
             and report.get('labels_generated') is False and report.get('dataset_generated') is False,
             'invalid_verifier_reply')
        # Recheck after the process, so a code change during verification
        # cannot be silently accepted. The checkout is a trusted local root,
        # not a sandbox for arbitrary concurrent adversarial filesystem edits.
        _engine(root)
        need(type(frames) is list, 'invalid_verifier_reply')
        if report['status'] == 'MATCH':
            need(report['replay_verified'] and len(frames) == len(body['items'])
                 and type(report.get('items')) is list and len(report['items']) == len(frames)
                 and all(type(row) is list and len(row) == item['selected']['width']
                         and all(type(x) is float and isfinite(x) and -1 <= x <= 4 for x in row)
                         and digest(row) == item['selected']['frame_sha256']
                         for row, item in zip(frames, report['items'], strict=True)),
                 'invalid_verifier_reply')
        else:
            need(not frames, 'invalid_verifier_reply')
        return Review(report, tuple(tuple(row) for row in frames))
    except Refused as exc:
        return Review(_failure(exc.reason, exc.status), ())
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, RecursionError):
        return Review(_failure('verifier_unavailable_or_invalid', 'BLOCKED'), ())


def _load_evidence(root, rl):
    # Derive only canonical names inside the explicitly requested directory.
    # Reject symlinks, extra files, or attacker-chosen seat/path strings.
    root = _regular(root, directory=True)
    referee = rl._load(_regular(root / 'referee.json'), rl.REFEREE)
    seats = referee['inputs']
    need(type(seats) is dict and seats
         and all(type(s) is str and s in tuple(map(str, range(1, 9))) for s in seats),
         'invalid_evidence_seats')
    names = {'referee.json'} | {f'inputs-seat{s}.json' for s in seats}
    need({p.name for p in root.iterdir()} == names, 'unexpected_evidence_members')
    for name in names:
        _regular(root / name)
    return rl.load(root)


def _encode_view(view, public_rules):
    """Invoke the existing BOT encoder with a genuine View, never a row."""
    from sim.model import View
    from . import observation
    need(isinstance(view, View), 'not_a_seat_view')
    return observation.frame(view, public_rules)


def _match(item, rl, public_rules):
    """Referee side. A successful verification is necessary, never permission."""
    archive = _regular(item['archive'])
    with archive.open('rb') as stream:
        blob = stream.read(rl.Limits().bytes + 1)
    envelope = rl.decode(blob, rl.Limits())
    from sim.session.codec import unwrap
    body = unwrap(envelope)
    # This adapter's verified scope is the bundled public reference rules.
    # Do not run real live-v1 or user-supplied rules as if already calibrated.
    need(rl.digest(body['start']['rules']) == rl.digest(public_rules.export()),
         'public_reference_rules_required', 'BLOCKED')
    evidence = _load_evidence(item['evidence'], rl)
    # Exact sim replay verification of BOTH document types and every field,
    # using host declarations supplied independently of the export.
    referee = evidence['referee']
    # An export names the kernel that made it. The claim is only used to explain a
    # refusal, never to accept anything.
    claimed = referee.get('engine')
    other_kernel = fingerprint(claimed) and claimed != ENGINE_KERNEL
    try:
        diffs = rl.verify(evidence, blob, family=item['family'], origins=item['origins'])
    except rl.ReplayError:
        # Kernels may record different events or openings for one command tape.
        # Such an archive stays valid for its own engine and is never converted.
        need(not other_kernel, 'original_engine_required', 'MISMATCH')
        raise
    version = referee.get('played_history_version')
    # No inference from an old raw root or a legacy digest. Re-export the
    # actual archive with the pinned verifier and verify EVERY field again.
    # A version marker alone is never proof: the complete replay comparison
    # also covers the normalized history hash and the original facts.
    if type(version) is not int or version != PLAYED_HISTORY_VERSION:
        raise Refused('evidence_reexport_required', 'MISMATCH')
    # This archive does replay here, but the facts were exported by another kernel.
    need(not other_kernel, 'evidence_reexport_required', 'MISMATCH')
    need(not diffs, 'evidence_replay_mismatch', 'MISMATCH')
    need(referee['engine'] == ENGINE_KERNEL and referee['rules']['fingerprint'] == PUBLIC_RULES
         and referee['family'] == item['family'] and referee['training_eligible'] is False
         and referee['legal_menu'] is None, 'unexpected_verified_identity')
    need(all('external' not in row['control'] or k in item['origins']
             for k, row in referee['origins'].items()), 'trusted_origin_missing', 'BLOCKED',
         replay_verified=True)
    seat, tick = item['seat'], item['tick']
    doc = evidence['inputs'].get(str(seat))
    need(doc is not None, 'wrong_seat', replay_verified=True)
    rows = [r for r in doc['rows'] if r['tick'] == tick]
    turns = [t for t in referee['turns'] if t['tick'] == tick and str(seat) in t['seats']]
    need(len(rows) == len(turns) == 1, 'wrong_decision_tick', replay_verified=True)
    row, turn = rows[0], turns[0]
    audit = turn['seats'][str(seat)]
    # Recover the real View type from the verified archive, not by allowing
    # untrusted JSON fields through a generic constructor or a dictionary.
    frames = []
    rl.reconstruct(rl.Session, envelope, rl.Limits(), expected=referee['match'],
                   capture=(seat, frames))
    view = frames[turn['turn']].view
    view_key = rl.digest(asdict(view))
    need(view.owner == seat and view.tick == tick and row['seat'] == seat
         and row['decision'] == audit['decision']
         and view_key == audit['view_sha256'] == rl.digest(row['view']), 'selected_view_mismatch')
    frame = _encode_view(view, public_rules)
    from . import observation
    report = dict(replay='MATCH',
                  identity={k: referee[k] for k in ('match', 'root', 'family', 'seed', 'opening', 'reverse',
                                                   'final_state', 'played_history_version', 'played_history')},
                  rules=referee['rules'], reconciliation=referee['reconciliation']['ok'],
                  selected=dict(seat=seat, tick=tick, decision=row['decision'],
                                view_sha256=view_key, encoder=observation.SCHEMA,
                                width=len(frame), frame_sha256=digest(frame)),
                  referee_audit=dict(terminal=referee['terminal'], origins=referee['origins'],
                                     seats=referee['audit'], selected= {k: audit[k] for k in
                                         ('orders', 'receipts', 'payments', 'refusals')}))
    return referee, report, frame


def _inspect(body, rl, public_rules):
    results, all_referees, frames = [], [], []
    for item in body['items']:
        try:
            referee, report, frame = _match(item, rl, public_rules)
        except Refused as exc:
            # Distinguish successfully replayed facts from an independently
            # missing origin or invalid requested selection. A batch is only
            # fully replay-verified if ALL of its records have been verified.
            return dict(report=_failure(exc.reason, exc.status,
                                        replay_verified=exc.replay_verified and
                                        len(results) == len(body['items']) - 1), frames=[])
        all_referees.append(referee)
        results.append(report)
        frames.append(frame)
    # Compare only fully replayed referee claims. BOT still owns all family/
    # reserved-seed and split checks; do not issue a dataset or partition file.
    links = rl.audit_set(all_referees)
    try:
        grouping = check([dict(family=r['family'], seed=r['seed'], match=r['match'], source='sim',
                               split=partition(r['family'], body['salt'])) for r in all_referees],
                         salt=body['salt'])
        bot_refusal = None
    except ValueError:
        grouping, bot_refusal = None, 'bot_partition_refused'
    fork = rl.compare_forks(all_referees) if body['fork'] else None
    selection_refusal = (fork is not None and fork['seat'] is not None and
                         any((i['seat'], i['tick']) != (fork['seat'], fork['tick'])
                             for i in body['items']))
    refusals = set(c for r in links for c in r['refusals'])
    if bot_refusal:
        refusals.add(bot_refusal)
    if fork is not None:
        refusals.update(fork['refusals'])
    if selection_refusal:
        refusals.add('selection_not_fork')
    report = dict(schema=REPORT, status='REFUSED' if refusals else 'MATCH',
                  replay_verified=True, training_eligible=False, legal_menu=None,
                  labels_generated=False, dataset_generated=False,
                  engine_revision=ENGINE_REVISION, engine_tree=ENGINE_TREE, engine_fingerprint=ENGINE_KERNEL,
                  required_played_history_version=PLAYED_HISTORY_VERSION,
                  public_reference_only=True, items=results, links=links,
                  bot_grouping=grouping, fork=fork, group_refusals=sorted(refusals))
    return dict(report=report, frames=[] if refusals else frames)


def _worker(engine):
    """Only launched in the isolated, pinned-engine process."""
    try:
        import sim
        from tools import rl_training_eligibility as rl
        need(Path(sim.__file__).resolve() == engine / 'sim/__init__.py'
             and Path(rl.__file__).resolve() == engine / 'tools/rl_training_eligibility.py',
             'verifier_import_collision', 'BLOCKED')
        need(rl.engine_fingerprint() == ENGINE_KERNEL, 'verifier_kernel_mismatch', 'BLOCKED')
        need(rl.PLAYED_HISTORY_VERSION == PLAYED_HISTORY_VERSION,
             'verifier_history_version_mismatch', 'BLOCKED')
        public_rules = sim.Rules.load()
        need(public_rules.fingerprint == PUBLIC_RULES, 'public_rules_mismatch', 'BLOCKED')
        body = _request(json.load(sys.stdin), Path.cwd())
        reply = _inspect(body, rl, public_rules)
    except Refused as exc:
        reply = dict(report=_failure(exc.reason, exc.status), frames=[])
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError,
            RecursionError, AssertionError):
        # Do not echo a corrupt archive's raw fields or arbitrary file paths.
        reply = dict(report=_failure('invalid_archive_or_evidence'), frames=[])
    print(json.dumps(reply, ensure_ascii=True, allow_nan=False))


def _unique(items):
    out = {}
    for key, value in items:
        need(key not in out, 'duplicate_host_request_field')
        out[key] = value
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True, help='pristine pinned external AOE2_sim checkout')
    parser.add_argument('--request', type=Path, required=True, help='trusted host JSON request (not the export)')
    args = parser.parse_args(argv)
    try:
        with args.request.open('rb') as f:
            raw = f.read(1024 * 1024 + 1)
        need(len(raw) <= 1024 * 1024, 'host_request_too_large')
        result = review(args.engine, json.loads(raw, object_pairs_hook=_unique),
                        base=args.request.resolve().parent)
    except Refused as exc:
        result = Review(_failure(exc.reason, exc.status), ())
    except (OSError, ValueError, TypeError, RecursionError):
        result = Review(_failure('host_request_unavailable', 'BLOCKED'), ())
    # CLI deliberately returns the audit report only, never a sample file or
    # raw seat/referee document. The API keeps actual frame probes separate.
    print(json.dumps(result.report, ensure_ascii=False, allow_nan=False, indent=2))
    return {'MATCH': 0, 'MISMATCH': 1, 'INVALID': 2, 'REFUSED': 3,
            'BLOCKED': 3}.get(result.report['status'], 2)


if __name__ == '__main__':
    raise SystemExit(main())

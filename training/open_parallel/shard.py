"""Offline cross-machine task sharding for one frozen formal open study.

One authoritative coordinator owns the study root, allocates non-overlapping unclaimed formal jobs
strictly from train/dev/calibration, and is the sole validator and publisher of returning result packs.
An authorized remote Linux compute host runs existing workers strictly inside its own temporary work
directory without ever touching the authoritative data root or sharing a cross-machine lock.

Supported formal producers:
- The current formal producer (v2 registration with open/selection.json.gz, gate.py, and v2 proofs).
- The registered earlier formal producer 52e5426e (clean checkout only; native v1 registration without
  gate/selection.json.gz, native 9-field proofs, exact code/study/order/profile/engine binding, never
  rewriting training/loop, existing registrations, games, proofs, or historical logs).

Security boundary:
- Task packs carry only the frozen protocol and order alongside cryptographic bindings to the study's
  existing registration, engine, profile, producer, split/ordinal/job, attempt and fork-replay requirement.
  They never include diagnostic cells, sealed schedules, test/qualification/league games or private data.
- Result packs carry only raw staged game files (and fork proofs when required). Remote seals provide
  transport integrity ONLY — remote claims, file hashes, summaries, labels, Q forks, payments, proofs,
  and audit logs are NEVER treated as a trust root.
- Before writing a single byte to attempts/ or the study directory, the authoritative coordinator
  re-verifies its live registration/claim/existing-file integrity, validates the archive strictly against
  its own authoritative shard record, checks exact file sets and identities via Part.check_game, and
  MANDATORILY executes independent authoritative proof.prove(...) on every played game. Whenever required
  or carrying Q evidence, all forks are replayed too (inline or individually with --branch-parallel).
  Both paths verify exact summary/evidence keys, economy and diagnostics.
- Mandatory authoritative replay always runs in isolated local processes, one per game or parent/fork, also with
  --workers 1. They follow the coordinator's rules for games: slots, processor, memory, disk, deadline and
  signals. A machine without room for one replay starts none. The import then pauses: nothing is staged or
  published, the shard keeps its lease, and the same command goes on later. Only whole reports of replays
  that this desk itself ran are kept for that, never anything the remote host claims.
- Before anything is unpacked the import adds up all blocks and inodes it may still write (space.py), and it
  asks again before every file and block. A shortage, a full disk or a signal pauses it. Until the last attempt
  is complete it takes back all it wrote. After that the state is `staging`, and the same command finishes it.
- Publication follows frozen split order without replacing any existing file. Re-importing the exact same
  legitimate result pack is an idempotent no-op; missing, conflicting, overlapping, revoked or forged
  packs are refused whole without polluting the study, attempts, or authoritative state.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import file_digest, sha256
from math import isfinite
import gzip
import hmac
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import tarfile
from tempfile import mkdtemp
import time
import zlib

from . import branching, cache, coordinator, guard, ledger, local, safeio, shard_branch, source, space, worker
from .evidence import CHECK
from .initialization import Inputs, PROFILE_FILES
from .source import FORKS, GAME, OWN, PARENT, SPLITS, require

TASK_SCHEMA = 'ab.open-parallel.shard-task.v1'
RESULT_SCHEMA = 'ab.open-parallel.shard-result.v1'
RECORD_SCHEMA = 'ab.open-parallel.shard-record.v1'
RECEIPT_SCHEMA = 'ab.open-parallel.shard-replayed.v1'
SHARDS_DIR = 'shards'
RECEIPTS_DIR = 'replayed'
TASK_INDEX, TASK_TAR = 'shard.json', 'task.tar'
RESULT_INDEX, RESULT_TAR = 'result.json', 'result.tar'
DEFAULT_TTL_HOURS = 24.0
CHUNK = 1 << 20
SHARD_ID_RE = re.compile(r'shard-[0-9]{4}-[0-9a-f]{12}')
HEX64 = re.compile(r'[0-9a-f]{64}')
FAILED_RE = re.compile(r'failed-[0-9a-f]{64}\.json\.gz')
ATTEMPT_RE = re.compile(r'game-[0-9]{4}-[0-9a-f]{16}-[1-9][0-9]*')
FORK_REPLAY_MODES = ('auto', 'all', 'none')
LEGACY_PROOF_CONTRACT = 'legacy-native.v1'
SUMMARY_KEYS = frozenset({
    'job', 'pool', 'engine', 'source', 'match', 'hash', 'seconds', 'status', 'winners', 'ending',
    'subject', 'opponent', 'evidence', 'probes', 'economy', 'diagnostics', 'recording', 'artifact',
})
EVIDENCE_KEYS = frozenset({'snapshot', 'execution', 'jobs', 'decisions', 'branches', 'probes'})
BASE_PROOF_KEYS = frozenset({
    'summary', 'match', 'snapshot', 'ending', 'frames', 'decisions', 'probes', 'forks', 'branches',
})


def _utc_now():
    return datetime.now(timezone.utc)


def _iso(dt):
    return dt.isoformat(timespec='milliseconds')


def _parse_iso(text):
    require(isinstance(text, str) and text, 'invalid timestamp')
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _plain(path, kind):
    info = os.lstat(path)
    reparse = getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    require(kind(info.st_mode) and not reparse, f'not an ordinary file or folder: {path}')
    return info


def _outside(path, *forbidden):
    target = Path(path).absolute()
    parent = target.parent.resolve()
    for root in forbidden:
        if root is None:
            continue
        base = Path(root).resolve() if Path(root).exists() else Path(os.path.abspath(root))
        require(not parent.is_relative_to(base) and not target.is_relative_to(base),
                f'output path must stay outside {base}')


def _sealed(protocol, body):
    return protocol.sealed(body)


def _unseal(protocol, record, expected=None):
    return protocol.unseal(record, expected)


def _dump_sealed(path, protocol, body):
    record = _sealed(protocol, body)
    ledger.dump(path, record)
    return record['sha256']


def _load_sealed(path, protocol, expected=None):
    st = _plain(path, stat.S_ISREG)
    record = json.loads(safeio.read(path, safeio.stamp(st)))
    body = _unseal(protocol, record, expected)
    return body, record['sha256']


def _is_hex64(value):
    return isinstance(value, str) and HEX64.fullmatch(value) is not None


class _Hashing:
    def __init__(self, stream):
        self.stream, self.hash = stream, sha256()

    def read(self, size):
        block = self.stream.read(size)
        self.hash.update(block)
        return block


class _ReservedTar:
    """Ask the filesystem again before each tar header, payload block and final padding."""
    def __init__(self, stream, room):
        self.stream, self.room = stream, room

    def tell(self):
        return self.stream.tell()

    def write(self, data):
        self.room.check()
        count = self.stream.write(data)
        self.stream.flush()
        self.room.spend('tar', count)
        return count


def _result_room(output, files, task, items, floor):
    room = space.RemoteSpace(output.parent, floor)
    c = room.costs
    size = 1024
    for name, path in files.items():
        info = tarfile.TarInfo(name)
        info.size = _plain(path, stat.S_ISREG).st_size
        size += len(info.tobuf(tarfile.PAX_FORMAT)) + (info.size+511)//512*512
    size = (size+tarfile.RECORDSIZE-1)//tarfile.RECORDSIZE*tarfile.RECORDSIZE
    index = len(json.dumps([task, items], indent=1).encode())+sum(len(name)+512 for name in files)
    room.bill.update(tar=c.file(size), index=c.file(index+space.NOTE),
                     folders=c.folders(1+sum(not p.exists() for p in output.parents)))
    room.check()
    return room


def _pack_tar(tar_path, files_map, *, room=None):
    """Write a deterministic PAX tar from {archive_path: disk_path}, returning tar metadata."""
    members = []
    with Path(tar_path).open('xb') as out:
        writer = _ReservedTar(out, room) if room else out
        with tarfile.open(fileobj=writer, mode='w', format=tarfile.PAX_FORMAT) as tar:
            for arcname in sorted(files_map):
                disk = Path(files_map[arcname])
                info_st = _plain(disk, stat.S_ISREG)
                ti = tarfile.TarInfo(arcname)
                ti.size = info_st.st_size
                ti.mode = 0o644
                ti.mtime = 0
                ti.uid = 0
                ti.gid = 0
                ti.uname = ''
                ti.gname = ''
                with safeio.reader(disk, safeio.stamp(info_st)) as f:
                    require(os.fstat(f.fileno()).st_size == info_st.st_size, f'file changed while packing: {arcname}')
                    h = _Hashing(f)
                    tar.addfile(ti, h)
                members.append(dict(path=arcname, size=ti.size, sha256=h.hash.hexdigest()))
        out.flush()
        os.fsync(out.fileno())
    with safeio.reader(tar_path) as f:
        size = os.fstat(f.fileno()).st_size
        digest_hex = file_digest(f, 'sha256').hexdigest()
    return dict(file=Path(tar_path).name, size=size, sha256=digest_hex, members=members)


def _tar_members(tar_path, tar_meta, *, allowed_fn):
    """The entries that this archive claims to have, all of them allowed. Its content is not looked at."""
    tar_path = Path(tar_path)
    require(isinstance(tar_meta, dict) and set(tar_meta) == {'file', 'size', 'sha256', 'members'}
            and tar_meta['file'] == tar_path.name
            and type(tar_meta['size']) is int and tar_meta['size'] > 0
            and _is_hex64(tar_meta['sha256'])
            and isinstance(tar_meta['members'], list) and tar_meta['members'],
            'malformed tar metadata')
    members = tar_meta['members']
    names = []
    for m in members:
        require(isinstance(m, dict) and set(m) == {'path', 'size', 'sha256'}
                and isinstance(m['path'], str) and type(m['size']) is int and m['size'] >= 0
                and _is_hex64(m['sha256']),
                'malformed tar member entry')
        p = m['path']
        require(not p.startswith('/') and '\\' not in p and '\0' not in p
                and '..' not in p.split('/') and '.' not in p.split('/')
                and allowed_fn(p),
                f'disallowed or unsafe archive path: {p}')
        names.append(p)
    require(all(a < b for a, b in zip(names, names[1:])), 'unordered or duplicated archive members')
    return members


def _verify_tar(tar_path, tar_meta, *, allowed_fn, extract_to=None, room=None):
    """Verify exact tar size, SHA-256, member allowlist and content; optionally extract into extract_to.

    room is the bill of an import. It is asked before every folder, file and block that is written.
    """
    tar_path = Path(tar_path)
    st = _plain(tar_path, stat.S_ISREG)
    members = _tar_members(tar_path, tar_meta, allowed_fn=allowed_fn)

    with safeio.reader(tar_path, safeio.stamp(st)) as raw:
        require(os.fstat(raw.fileno()).st_size == tar_meta['size']
                and file_digest(raw, 'sha256').hexdigest() == tar_meta['sha256'],
                'archive damaged or does not match manifest')
        raw.seek(0)
        try:
            with tarfile.open(fileobj=raw, mode='r:') as tar:
                for want in members:
                    info = tar.next()
                    name = want['path']
                    require(info is not None and info.name == name and info.type == tarfile.REGTYPE
                            and not info.issparse() and info.size == want['size'],
                            f'missing, extra or irregular archive member near {name}')
                    stream = tar.extractfile(info)
                    require(stream is not None, f'unreadable archive member: {name}')
                    h, seen = _Hashing(stream), 0
                    out = None
                    if extract_to is not None:
                        if room is not None:
                            room.check()
                        dest = Path(extract_to).joinpath(*name.split('/'))
                        new = sum(not p.exists() for p in dest.parents)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        out = dest.open('xb')
                        if room is not None:
                            room.paid('unpack', room.costs.folders(new)+room.costs.file(0))
                    try:
                        while block := h.read(CHUNK):
                            seen += len(block)
                            if out is not None:
                                if room is not None:
                                    room.check()
                                out.write(block)
                                if room is not None:
                                    out.flush()
                                    room.spend('unpack', len(block))
                        if out is not None:
                            out.flush()
                            os.fsync(out.fileno())
                    finally:
                        if out is not None:
                            out.close()
                    require(seen == want['size'] and h.hash.hexdigest() == want['sha256'],
                            f'damaged archive member: {name}')
                require(tar.next() is None, 'unlisted trailing member in archive')
        except tarfile.TarError as e:
            raise ValueError(f'unreadable archive: {e}') from e


def _check_profile(protocol_mod, frozen, profile_dir, *, inputs=None):
    """Verify profile files exist as ordinary files and match the frozen protocol canonically."""
    profile_dir = Path(profile_dir)
    paths = [profile_dir/name for name in PROFILE_FILES]
    for p in paths:
        _plain(p, stat.S_ISREG)
    rules, book = (json.loads(safeio.read(p, inputs.stamp(p) if inputs else None)) for p in paths)
    digest = protocol_mod.digest
    plan, prof = frozen['plan'], frozen['profile']
    require(digest(rules) == digest(frozen['rules']) and plan['profile']['rules'] == prof['rules'],
            'profile rules do not match the frozen study')
    require(digest(book) == plan['profile']['book'],
            'profile opening book does not match the frozen study')
    ext_book = deepcopy(book)
    if 'opening' in plan:
        start = plan['opening']
        require(all(start[k] == plan['profile'][k] for k in ('rules', 'book')),
                'plan extends another profile than it names')
        ext_book['start'].extend(deepcopy(start['add']))
        if 'safe_radius' in start:
            require(isinstance(ext_book.get('landscape'), dict), 'profile book has no landscape')
            ext_book['landscape']['safe_radius'] = start['safe_radius']
    require(digest(ext_book) == digest(frozen['book']) == prof['book'],
            'extended profile opening book does not match the frozen study')
    return dict(frozen=deepcopy(prof), plan=deepcopy(plan['profile']),
                rules_digest=digest(rules), book_digest=digest(book))


def _producer_kind(producer):
    """Return 'current' for current formal producer or 'earlier' for a clean registered earlier producer."""
    if producer.proofs is not None and producer.gate is not None:
        return 'current'
    if (producer.proofs is None and producer.gate is None
            and producer.root != OWN
            and producer.revision in source.EARLIER
            and not producer.changed
            and producer.loop == source.EARLIER[producer.revision]):
        return 'earlier'
    raise ValueError('offline sharding requires the current formal producer or a clean registered earlier producer')


def expected_proof(producer, frozen, order, job, summary, role, ev_doc):
    """Build the exact native proof document for this producer (current v2 or earlier 9-field native)."""
    require(role in (PARENT, FORKS), f'unknown proof role: {role}')
    if producer.proofs is not None:
        return producer.proofs.expected(frozen, order, job, summary, role, ev_doc)
    body = producer.protocol.unseal(ev_doc['snapshot'])
    starts = [p for p in ev_doc['probes'] if p['status'] == 'branched']
    groups = ev_doc['branches']
    require(producer.digest(ev_doc['probes']) == producer.digest(summary['probes'])
            and len(starts) == len(groups) and body['branch'] == summary['match'],
            'evidence mismatch while building native earlier proof')
    return dict(
        summary=producer.digest(summary),
        match=summary['match'],
        snapshot=ev_doc['snapshot']['sha256'],
        ending=summary['ending'],
        frames=len(body['tape']),
        decisions=len(ev_doc['decisions']),
        probes=len(starts),
        forks=sum(map(len, groups)) if role == FORKS else 0,
        branches=role == FORKS,
    )


def proof_differs(producer, found, wanted, *, whole=True):
    """Field names where found differs from wanted, distinguishing bool vs int via canonical digest."""
    if producer.proofs is not None:
        return producer.proofs.differs(found, wanted, whole=whole)
    if not isinstance(found, dict):
        return ['form']
    keys = {*found, *wanted} if whole else wanted
    return sorted(k for k in keys
                  if k not in found or k not in wanted
                  or producer.digest(found[k]) != producer.digest(wanted[k]))


def _needs_fork_replay(require_fork_replay, summary, ev_doc, stored_rec, options):
    """True whenever fork replay is mandatory OR the game carries any Q forks, interventions, or payments."""
    if require_fork_replay:
        return True
    if ev_doc.get('branches'):
        return True
    if any(p.get('status') == 'branched' for p in ev_doc.get('probes', ())):
        return True
    if any(p.get('status') == 'branched' for p in summary.get('probes', ())):
        return True
    if isinstance(stored_rec, dict) and stored_rec.get('q'):
        return True
    if 'q' in options.get('tasks', ()):
        if any('effect' in p or 'execution' in p for p in ev_doc.get('probes', ())):
            return True
    return False


def _run_authoritative_prove(part, ref_root, job, summary, options, *, branches, ev_doc):
    """Run the producer's real proof.prove(...) while also checking economy, diagnostics and screen-switch."""
    proof_mod = part.source.proof
    games_mod = part.source.games
    digest = part.source.digest
    runner_cls = proof_mod.Runner
    orig_reopen = proof_mod.reopen
    orig_cls_step = runner_cls.step
    economy_s = options.get('economy_s', 900)
    seat = job['seat']
    no_pay_probes = {
        p['tick']: p for p in ev_doc.get('probes', ())
        if p.get('trigger') == 'screen-switch' and p.get('status') == 'no-payment-difference'
    }
    captured = {}

    def tracked_reopen(*a, **kw):
        run, bindings = orig_reopen(*a, **kw)
        captured['run'] = run
        captured['economy'] = None
        captured['checked_no_pay'] = set()
        return run, bindings

    def tracked_step(self, *sa, **skw):
        if self is captured.get('run'):
            tick_before = self.session.tick
            if tick_before in no_pay_probes and tick_before not in captured['checked_no_pay']:
                p = no_pay_probes[tick_before]
                eff = games_mod.production_effect(self, seat, p['choices'])
                require(digest(eff) == digest(p.get('effect')),
                        'screen-switch production effect disagrees with authoritative replay')
                captured['checked_no_pay'].add(tick_before)
            res = orig_cls_step(self, *sa, **skw)
            if captured['economy'] is None and self.session.time >= economy_s:
                ec = games_mod._outcomes(self, seat)
                captured['economy'] = dict(second=self.session.time, **{k: ec[k] for k in (
                    'workers', 'income', 'military', 'losses', 'age', 'opportunities', 'completed')})
            return res
        return orig_cls_step(self, *sa, **skw)

    proof_mod.reopen = tracked_reopen
    runner_cls.step = tracked_step
    try:
        found = proof_mod.prove(ref_root, part.pool(), summary, branches=branches, options=options)
    finally:
        proof_mod.reopen = orig_reopen
        runner_cls.step = orig_cls_step

    require('run' in captured, 'authoritative replay did not execute reopen')
    require(captured['checked_no_pay'] == set(no_pay_probes),
            'screen-switch no-payment-difference probe not reached during authoritative replay')
    run = captured['run']
    expected_economy = captured['economy']
    expected_diag = {str(k): a.report() for k, (a, _) in run.agents.items()
                     if run.players[k].get('diagnostic')}
    return found, expected_economy, expected_diag


def _checked_replay(part, position, item_stage, summary, ev_doc, proof_role):
    """Both replay paths must check economy, diagnostics, no-payment probes and all native facts."""
    job, digest = part.jobs[position-1], part.source.digest
    sp = job['split']
    options = part.options(sp)
    found_proof, expected_economy, expected_diag = _run_authoritative_prove(
        part, item_stage/'reference'/sp, job, summary, options, branches=proof_role == FORKS, ev_doc=ev_doc)
    require(digest(summary['economy']) == digest(expected_economy),
            f'summary economy snapshot disagrees with authoritative replay at pos {position}')
    require(digest(summary['diagnostics']) == digest(expected_diag),
            f'summary diagnostics disagrees with authoritative replay at pos {position}')

    wanted_proof = expected_proof(part.source, part.frozen, part.order, job, summary, proof_role, ev_doc)
    other = sorted(k for k in found_proof
                   if k not in wanted_proof or digest(found_proof[k]) != digest(wanted_proof[k]))
    require(set(found_proof) == BASE_PROOF_KEYS and not other,
            f'authoritative replay proof disagrees with recording at pos {position}: {", ".join(other)}')

    return found_proof, wanted_proof


def verify_staged_parent(part, position, game_files, piece):
    """An independent natural replay only. Its report cannot authorize any fork or publication."""
    row = part.check_game(position, part.home, game_files)
    require(row['state'] == 'played', 'missing staged game for parent verification')
    summary, document, _, _ = branching._verified_replay_archive(part, position, probe_count=piece['probe_count'])
    found, _ = _checked_replay(part, position, part.home, summary, document, PARENT)
    return found


def verify_staged_game(part, position, item_stage, raw_game_files, *, require_fork_replay,
                       remote_proof_path=None):
    """Authoritatively verify one staged remote game via Part.check_game + mandatory proof.prove.

    Never trusts remote summary outcomes, π/V/Q labels, Q forks, payments, remote proofs, or seals.
    """
    row = part.check_game(position, item_stage, raw_game_files)
    require(row['state'] in ('played', 'failed'), f'unexpected checked state for position {position}')
    if row['state'] == 'failed':
        require(remote_proof_path is None, f'unexpected proof file for failed position {position}')
        return dict(row=row, state='failed', replay_branches=False,
                    proof_role=None, wanted_proof=None, proof_digest=None)

    archive, digest = part.source.archive, part.source.digest
    job = part.jobs[position - 1]
    sp = job['split']
    options = part.options(sp)
    gfolder = item_stage/part.folder(position)
    summary = archive.read(gfolder/'summary.json.gz')
    require(isinstance(summary, dict) and set(summary) == SUMMARY_KEYS,
            f'unexpected summary fields at pos {position}')
    ev_doc = archive.read(gfolder/'evidence.json.gz', summary['evidence'])
    require(isinstance(ev_doc, dict) and set(ev_doc) == EVIDENCE_KEYS,
            f'unexpected evidence fields at pos {position}')
    stored_rec = archive.read(gfolder/'recording.json.gz', summary['recording'])

    replay_branches = _needs_fork_replay(require_fork_replay, summary, ev_doc, stored_rec, options)
    proof_role = FORKS if replay_branches else PARENT
    _, wanted_proof = _checked_replay(part, position, item_stage, summary, ev_doc, proof_role)

    if require_fork_replay:
        require(remote_proof_path is not None and Path(remote_proof_path).is_file(),
                f'missing remote fork proof for position {position}')
        remote_proof = archive.read(remote_proof_path)
        diff = proof_differs(part.source, remote_proof, wanted_proof, whole=True)
        require(not diff, f'remote fork proof disagrees with authoritative proof at pos {position}: {", ".join(diff)}')
    else:
        require(remote_proof_path is None, f'unexpected remote proof file for position {position}')

    return dict(
        row=row,
        state='played',
        replay_branches=replay_branches,
        proof_role=proof_role,
        wanted_proof=wanted_proof,
        proof_digest=digest(wanted_proof),
    )


def _require_formal_part(part):
    require(part.sheet is not None and part.name == part.source.tool.FORMAL,
            'offline sharding supports only a registered formal open study (--part formal)')
    return _producer_kind(part.source)


def _registration_binding(part):
    """Live formal registration binding read directly from authoritative study files.

    Supports both current v2 registration (with gate/selection.json.gz) and registered earlier
    producer 52e5426e v1 registration (without gate/selection.json.gz, explicitly marked).
    Includes only the SHA-256 digest of open/sealed-schedule.json, never the sealed schedule itself.
    """
    _require_formal_part(part)
    tool, digest = part.source.tool, part.source.digest
    reg_path = part.home/'open'/'registration.json.gz'
    sealed_path = part.home/'open'/tool.SEALED
    _plain(reg_path, stat.S_ISREG)
    _plain(sealed_path, stat.S_ISREG)
    with part.history.gate_reads():
        reg = tool.registered(part.sheet, part.home)
    step = part.step()
    require(step['status'] == 'selected' and step['cell'] == reg['cell']
            and step['mode'] == reg['mode'] and digest(step) == digest(reg['decision']),
            'live diagnosis no longer matches the formal registration')
    out = dict(
        schema=reg['schema'],
        sheet_name=part.sheet['name'],
        sheet_digest=reg['sheet'],
        study=reg['study'],
        cell=reg['cell'],
        mode=reg['mode'],
        decision=deepcopy(reg['decision']),
        registration_digest=digest(reg),
        sealed_digest=reg['sealed'],
    )
    if part.source.gate is not None:
        sel_path = part.home/'open'/part.source.gate.SELECTION
        _plain(sel_path, stat.S_ISREG)
        sel = part.history.read_archive(sel_path)
        require(reg['selection'] == digest(sel), 'registration selection digest mismatch')
        out.update(
            gate='v2',
            selection_digest=reg['selection'],
            diagnosis_code=deepcopy(sel['diagnosis']),
            diagnosis_digest=digest(sel['diagnosis']),
        )
    else:
        require('selection' not in reg, 'earlier v1 registration unexpectedly contains selection')
        diag_codes = []
        for c in part.sheet['matrix']['cells']:
            with part.history.gate_reads():
                chome = tool._home(part.base, part.source.sheets.cell(part.sheet, c['name']))
            if chome is not None:
                corder_path = chome/'pilot/order.json.gz'
                _plain(corder_path, stat.S_ISREG)
                corder = part.history.read_archive(corder_path)
                diag_codes.append(corder['code'])
        require(diag_codes, 'incomplete source: no diagnostic cell found behind earlier formal study')
        require(len({digest(code) for code in diag_codes}) == 1,
                'diagnostic cells behind earlier formal study have mixed producer codes')
        diag_code = diag_codes[0]
        require(diag_code == part.order['code'],
                'earlier formal study producer code differs from its diagnostic cells')
        out.update(
            gate='none-legacy-v1',
            selection_digest=None,
            diagnosis_code=deepcopy(diag_code),
            diagnosis_digest=digest(diag_code),
        )
    return out


def _producer_binding(part):
    kind = _require_formal_part(part)
    live_code = part.source.pool.build_id()
    require(part.order['code'] == live_code, 'frozen order code differs from live producer')
    require(part.frozen['engine'] == part.source.digest(part.order['code']),
            'frozen protocol engine differs from frozen order code')
    if kind == 'current':
        who = part.source.proofs.producer(part.frozen, part.order)
        require(who == 'current', f'formal study belongs to producer {who}, not current')
        proof_contract = part.source.proofs.SCHEMA
    else:
        require(part.source.revision in source.EARLIER
                and not part.source.changed
                and part.source.loop == source.EARLIER[part.source.revision] == part.order['code']['loop'],
                'earlier formal producer checkout does not match registered earlier revision')
        proof_contract = LEGACY_PROOF_CONTRACT
    return dict(
        role=kind,
        proof_contract=proof_contract,
        code=deepcopy(part.order['code']),
        loop=part.source.loop,
        siege=part.order['code']['siege'],
        revision=part.source.revision,
        changed=bool(part.source.changed),
    )


def _fork_proof_positions(part, mode):
    """Exact positions that require full fork replay under the committed sheet's formal rules."""
    if mode != part.source.sheets.FULL:
        return set()
    out = set()
    for split, wanted in part.sheet['formal']['fork_proof_families'].items():
        positions = part._split_positions[split]
        first = list(dict.fromkeys(part.jobs[p-1]['family'] for p in positions))[:wanted]
        first_set = set(first)
        for p in positions:
            if part.jobs[p-1]['family'] in first_set:
                out.add(p)
    return out


# --- authoritative shard ledger ---

def _shards_dir(desk):
    return desk.folder/SHARDS_DIR


def _record_path(desk, shard_id):
    require(isinstance(shard_id, str) and SHARD_ID_RE.fullmatch(shard_id) is not None,
            f'invalid shard_id: {shard_id}')
    return _shards_dir(desk)/f'{shard_id}.json'


def _validate_record_shape(record, expected_id=None):
    require(isinstance(record, dict) and record.get('schema') == RECORD_SCHEMA
            and isinstance(record.get('shard_id'), str)
            and SHARD_ID_RE.fullmatch(record['shard_id']) is not None
            and (expected_id is None or record['shard_id'] == expected_id)
            and record.get('state') in ('open', 'staging', 'imported', 'released')
            and _is_hex64(record.get('task_seal'))
            and isinstance(record.get('task_body'), dict),
            'corrupt or malformed authoritative shard record')
    body = record['task_body']
    require(body.get('schema') == TASK_SCHEMA and body.get('shard_id') == record['shard_id']
            and isinstance(body.get('tasks'), list) and body['tasks'],
            'malformed task_body in authoritative shard record')
    return record


def _load_record_file(path, protocol_mod):
    expected_id = path.stem
    body, _ = _load_sealed(path, protocol_mod)
    return _validate_record_shape(body, expected_id)


def _load_records(desk, protocol_mod):
    folder = _shards_dir(desk)
    if not folder.exists():
        return []
    _plain(folder, stat.S_ISDIR)
    out = []
    for p in sorted(folder.glob('*.json')):
        if p.name.startswith('.pending-'):
            continue
        out.append(_load_record_file(p, protocol_mod))
    return out


def _save_record(desk, protocol_mod, record):
    _validate_record_shape(record)
    folder = _shards_dir(desk)
    folder.mkdir(parents=True, exist_ok=True)
    seal = _dump_sealed(_record_path(desk, record['shard_id']), protocol_mod, record)
    _sync_dir(folder)
    return seal


def _sync_dir(folder):
    handle = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def open_positions(desk, protocol_mod, binding=None):
    """{position: shard_id} currently leased by open or staging shards on this authoritative desk."""
    return _leases(_load_records(desk, protocol_mod), binding)


def _leases(records, binding):
    out = {}
    for rec in records:
        body = rec['task_body']
        if binding is not None:
            require(body.get('binding') == binding,
                    f'shard record {rec["shard_id"]} belongs to another study or code')
        if rec['state'] in ('open', 'staging'):
            for t in body['tasks']:
                pos = t['ordinal']
                require(pos not in out, f'overlapping active shard lease for position {pos}')
                out[pos] = rec['shard_id']
    return out


def _attempt_numbers(desk, records):
    """Largest number already used for each game, including revoked leases and lost local attempts."""
    used = Counter()
    for rec in records:
        for t in rec['task_body']['tasks']:
            key = t['ordinal'], t['job'][:16]
            used[key] = max(used[key], t['attempt_number'])
    for path in (desk.folder/'attempts').glob('game-*'):
        if ATTEMPT_RE.fullmatch(path.name):
            _, pos, job, number = path.name.split('-')
            used[int(pos), job] = max(used[int(pos), job], int(number))
    return used


def _next_proof_attempt_name(desk, role, position, job):
    require(role in (PARENT, FORKS), f'unknown proof role: {role}')
    prefix = f'{role}-{position:04}-{job[:16]}-'
    known = []
    attempts_dir = desk.folder/'attempts'
    if attempts_dir.is_dir():
        for p in attempts_dir.glob(prefix+'*'):
            tail = p.name.rpartition('-')[2]
            if tail.isdigit():
                known.append(int(tail))
    return f'{prefix}{max(known, default=0)+1}'


def _active_attempt_positions(desk):
    """Positions that have an unclosed complete or running game attempt in desk/attempts/."""
    rows = ledger.events(desk.folder)[0]
    closed = {r['attempt'] for r in rows if r['event'] in ('published', 'refused', 'superseded')}
    busy = {}
    for a in desk.attempts(skip_closed=closed):
        if a.task.get('kind') != GAME:
            continue
        if a.result is None:
            if guard.held(a.task['claim']):
                busy[a.task['position']] = a.folder.name
        elif a.folder.name not in closed:
            busy[a.task['position']] = a.folder.name
    return busy


def _task_bundle_allowed(path):
    return path in source.COPIES


def _validate_task_body(body):
    require(isinstance(body, dict) and body.get('schema') == TASK_SCHEMA, 'unknown shard task schema')
    req_keys = {'schema', 'shard_id', 'created_at', 'expires_at', 'study_folder', 'binding', 'registration',
                'protocol_digest', 'order_digest', 'engine', 'profile', 'producer', 'retry_failed', 'tasks', 'tar'}
    require(set(body) == req_keys, 'unexpected fields in shard task manifest')
    require(isinstance(body['shard_id'], str) and SHARD_ID_RE.fullmatch(body['shard_id']) is not None,
            'invalid shard_id')
    _parse_iso(body['created_at'])
    if body['expires_at'] is not None:
        _parse_iso(body['expires_at'])
    require(isinstance(body['study_folder'], str) and bool(body['study_folder']), 'invalid study_folder')
    require(isinstance(body['binding'], dict) and set(body['binding']) == {'study', 'code'}
            and _is_hex64(body['binding']['study']) and isinstance(body['binding']['code'], dict),
            'invalid shard binding')
    require(isinstance(body['registration'], dict) and _is_hex64(body['protocol_digest'])
            and _is_hex64(body['order_digest']) and isinstance(body['engine'], dict)
            and isinstance(body['profile'], dict) and isinstance(body['producer'], dict)
            and body['producer'].get('role') in ('current', 'earlier')
            and isinstance(body['producer'].get('proof_contract'), str)
            and type(body['retry_failed']) is bool,
            'invalid shard metadata fields')
    tasks = body['tasks']
    require(isinstance(tasks, list) and tasks, 'shard has no tasks')
    seen_pos, seen_jobs = set(), set()
    prev_pos = 0
    for t in tasks:
        require(isinstance(t, dict) and set(t) == {
            'split', 'ordinal', 'split_ordinal', 'job', 'artifact', 'attempt', 'attempt_number',
            'retry', 'fork_proof_mandatory', 'require_fork_replay', 'job_spec'},
            'malformed shard task entry')
        pos = t['ordinal']
        require(t['split'] in SPLITS and type(pos) is int and pos > prev_pos
                and type(t['split_ordinal']) is int and t['split_ordinal'] > 0
                and _is_hex64(t['job']) and _is_hex64(t['artifact'])
                and isinstance(t['attempt'], str) and ATTEMPT_RE.fullmatch(t['attempt']) is not None
                and type(t['attempt_number']) is int and t['attempt_number'] > 0
                and type(t['retry']) is bool and type(t['fork_proof_mandatory']) is bool
                and type(t['require_fork_replay']) is bool and isinstance(t['job_spec'], dict),
                'invalid task entry fields')
        require(not t['fork_proof_mandatory'] or t['require_fork_replay'],
                f'task {pos} relaxes mandatory formal fork proof requirement')
        require(t['attempt'] == f'game-{pos:04}-{t["job"][:16]}-{t["attempt_number"]}',
                'attempt name does not match ordinal, job and attempt_number')
        require(pos not in seen_pos and t['job'] not in seen_jobs, 'duplicate task in shard')
        seen_pos.add(pos)
        seen_jobs.add(t['job'])
        prev_pos = pos
    return body


def _read_task_pack(shard_dir, protocol_mod, seal, *, extract_to=None):
    shard_dir = Path(shard_dir)
    _plain(shard_dir, stat.S_ISDIR)
    names = {p.name for p in shard_dir.iterdir()}
    require(names == {TASK_INDEX, TASK_TAR},
            f'task pack must contain only {TASK_INDEX} and {TASK_TAR}, found: {sorted(names)}')
    body, actual_seal = _load_sealed(shard_dir/TASK_INDEX, protocol_mod, seal)
    _validate_task_body(body)
    _verify_tar(shard_dir/TASK_TAR, body['tar'], allowed_fn=_task_bundle_allowed, extract_to=extract_to)
    return body, actual_seal


def _expected_item_prefix(t):
    return f'items/{t["ordinal"]:04}-{t["job"]}'


def _result_member_allowed(tasks_by_prefix):
    def check(path):
        parts = path.split('/')
        if len(parts) < 3 or parts[0] != 'items':
            return False
        prefix = f'{parts[0]}/{parts[1]}'
        t = tasks_by_prefix.get(prefix)
        if t is None:
            return False
        rel = '/'.join(parts[2:])
        split, art, job = t['split'], t['artifact'], t['job']
        if rel == f'reference/{split}/{source.SCHEDULE}':
            return True
        game_prefix = f'reference/{split}/games/{art}/'
        if rel.startswith(game_prefix):
            fname = rel[len(game_prefix):]
            if '/' in fname:
                return False
            return fname in source.FILES or FAILED_RE.fullmatch(fname) is not None
        if t['require_fork_replay'] and rel == f'pilot/{source.FOLDERS[FORKS]}/{job}.json.gz':
            return True
        return False
    return check


def _validate_result_body(body):
    require(isinstance(body, dict) and body.get('schema') == RESULT_SCHEMA, 'unknown shard result schema')
    req_keys = {'schema', 'shard_id', 'task_seal', 'study_folder', 'binding', 'registration',
                'engine', 'profile', 'producer', 'complete', 'items', 'tar'}
    require(set(body) == req_keys, 'unexpected fields in shard result manifest')
    require(isinstance(body['shard_id'], str) and SHARD_ID_RE.fullmatch(body['shard_id']) is not None
            and _is_hex64(body['task_seal']) and isinstance(body['study_folder'], str)
            and isinstance(body['binding'], dict) and isinstance(body['registration'], dict)
            and isinstance(body['engine'], dict) and isinstance(body['profile'], dict)
            and isinstance(body['producer'], dict) and type(body['complete']) is bool
            and isinstance(body['items'], list) and body['items'],
            'malformed shard result fields')
    for it in body['items']:
        require(isinstance(it, dict) and set(it) == {
            'ordinal', 'split', 'split_ordinal', 'job', 'artifact', 'attempt',
            'state', 'require_fork_replay', 'files'},
            'malformed shard result item')
        require(it['split'] in SPLITS and type(it['ordinal']) is int and it['ordinal'] > 0
                and type(it['split_ordinal']) is int and it['split_ordinal'] > 0
                and _is_hex64(it['job']) and _is_hex64(it['artifact'])
                and isinstance(it['attempt'], str) and ATTEMPT_RE.fullmatch(it['attempt']) is not None
                and it['state'] in ('played', 'failed')
                and type(it['require_fork_replay']) is bool
                and isinstance(it['files'], list) and it['files']
                and all(isinstance(f, str) for f in it['files']),
                'invalid shard result item values')
    return body


def _make_coord(part, select, engine, profile, limits, launch, say):
    """Build a Coordinator instance to reuse authoritative survey/claim/link/closure invariants."""
    limits = limits or coordinator.Limits(1, worker_gib=.15, reserve_gib=.05, disk_gib=0.)
    return coordinator.Coordinator(
        part, select, GAME, engine=engine, profile=profile, limits=limits, launch=launch, say=say)


def _boundary(coord):
    coord._unmoved()  # includes History.unchanged, the proofs and all authorized appends
    if coord.part.history is not None and coord.part.history.profile is not None:
        coord.part.history.boundary(coord.desk)


def _bindings(coord, profile):
    part = coord.part
    if part.history is not None:
        part.history.bind_shard([Path(profile)/name for name in PROFILE_FILES])
    inputs = part._inputs if part.history is not None and part.run is not None else None
    live = (_registration_binding(part), _check_profile(part.source.protocol, part.frozen, profile, inputs=inputs),
            _producer_binding(part))
    _boundary(coord)
    return live


def _authoritative_prologue(coord, part):
    """Acquire exclusive coordinator lock, check foreign writers, claim formal registration, and survey disk."""
    start = time.monotonic()
    _require_formal_part(part)
    part.claim()
    coord._alone()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    coord.desk.open(f'{stamp}-{time.time_ns()}-{os.getpid()}', part.binding(), recheck=part.check_migration)
    try:
        # The previous coordinator may have died while a helper was still exiting.
        # Do this before even the survey can occupy a slot on the new desk.
        guard.idle_claims(coord.desk.folder/'claims', part.keys, remote=False)
        recorded = coord._survey()
        surveyed = time.monotonic()
        require(not coord.repair, f'games {coord.repair} lack files, run collect first')
        require(not part.source.pilot._later(part.home), 'a later stage already used this study')
        proofs = 0
        for pos in sorted(recorded):
            for role in (PARENT, FORKS):
                proofs += int(part.proved(pos, role, describe=coord.evidence.describe_path))
        history = dict(recorded=len(recorded), proofs=proofs, checked_cached=coord.stats['checked_cached'],
                       checked_inspected=coord.stats['checked_inspected'], survey_seconds=round(surveyed-start, 6),
                       proof_seconds=round(time.monotonic()-surveyed, 6))
        coord.say(dict(stage='shard-history', run=coord.desk.run, **history))
        return history
    except BaseException:
        coord.desk.close()
        raise


# --- 1. AUTHORITATIVE EXPORT ---

def export_shard(part, select, *, engine, profile, output, split=None, upto=None, count=None, skip=0,
                 positions=None, retry_failed=False, fork_replay='auto', ttl_hours=DEFAULT_TTL_HOURS,
                 limits=None, launch=None, say=None):
    """Authoritative coordinator: allocate non-overlapping formal tasks and write a minimal sealed task pack."""
    spec = dict(output=output, split=split, upto=upto, count=count, skip=skip, positions=positions,
                retry_failed=retry_failed, fork_replay=fork_replay, ttl_hours=ttl_hours)
    return _export(part, select, [spec], engine, profile, limits, launch, say, batch=False)


def export_shards(part, select, *, engine, profile, packs, limits=None, launch=None, say=None):
    """Allocate a list of export_shard specifications, in order, under one exclusive desk lock."""
    return _export(part, select, packs, engine, profile, limits, launch, say, batch=True)


def _export_spec(part, desk, *, output, split=None, upto=None, count=None, skip=0, positions=None,
                 retry_failed=False, fork_replay='auto', ttl_hours=DEFAULT_TTL_HOURS):
    require(fork_replay in FORK_REPLAY_MODES, f'invalid --fork-replay: {fork_replay}')
    require(type(skip) is int and skip >= 0, '--skip must be a non-negative integer')
    require(count is None or (type(count) is int and count > 0), '--count must be a positive integer')
    require(ttl_hours is None or (type(ttl_hours) in (int, float) and isfinite(ttl_hours) and ttl_hours > 0),
            '--ttl-hours must be positive')
    require(split is None or split in SPLITS, 'only train, dev and calibration splits are allowed')

    require(type(retry_failed) is bool, 'retry_failed must be a boolean')
    if ttl_hours is not None:
        try:
            _iso(_utc_now() + timedelta(hours=ttl_hours))
        except OverflowError as e:
            raise ValueError('lease expiry is out of range') from e
    if positions is not None:
        require(count is None and skip == 0, '--positions cannot be combined with --count or --skip')
        require(isinstance(positions, (list, tuple)) and positions, '--positions cannot be empty')
        require(all(type(p) is int for p in positions), '--positions must contain integers')
        require(len(set(positions)) == len(positions), 'duplicate positions requested')
    require(isinstance(output, (str, Path)) and str(output), 'invalid task pack path')
    path = Path(output).absolute()
    require(path.name not in ('', '..') and not path.is_symlink(), 'invalid task pack path')
    path = path.parent.resolve()/path.name
    _outside(path, part.base, desk.folder)
    return dict(output=str(path), split=split, upto=upto, count=count, skip=skip, positions=positions,
                retry_failed=retry_failed, fork_replay=fork_replay, ttl_hours=ttl_hours)


def _choose_tasks(part, leased, active_attempts, states, used, fork_mandatory, *,
                  split, upto, count, skip, positions, retry_failed, fork_replay, **_):
    scope = part.scope(upto, split)
    scope_set = set(scope)
    for pos in (scope if positions is None else scope_set.intersection(positions)):
        if pos not in states:
            states[pos] = part.state(pos)
    if positions is not None:
        for p in positions:
            require(1 <= p <= len(part.jobs) and p in scope_set,
                    f'position {p} is outside requested formal train/dev/calibration scope')
            st = states[p]
            require(st != 'played', f'position {p} is already played')
            require(st != 'failed' or retry_failed,
                    f'position {p} is failed; pass --retry-failed to re-export it')
            if p in leased:
                raise ValueError(f'position {p} is already leased by active shard {leased[p]}')
            if p in active_attempts:
                raise ValueError(f'position {p} already has an active/staged attempt {active_attempts[p]}')
        chosen = sorted(positions)
    else:
        pool_positions = [p for p in scope if p not in leased and p not in active_attempts
                          and states[p] != 'played' and (retry_failed or states[p] != 'failed')][skip:]
        chosen = pool_positions[:count] if count is not None else pool_positions
        require(chosen, 'no unclaimed eligible formal positions available in scope')

    tasks = []
    for pos in chosen:
        job = part.jobs[pos - 1]
        sp = job['split']
        require(sp in SPLITS, f'position {pos} belongs to disallowed split {sp}')
        job_key = part.keys[pos - 1]
        att_num = used[pos, job_key[:16]] + 1
        att_name = f'game-{pos:04}-{job_key[:16]}-{att_num}'
        mandatory = pos in fork_mandatory
        require(not (mandatory and fork_replay == 'none'),
                f'position {pos} requires a mandatory formal fork proof; --fork-replay none cannot relax it')
        req_forks = mandatory if fork_replay == 'auto' else (fork_replay == 'all')
        tasks.append(dict(
            split=sp,
            ordinal=pos,
            split_ordinal=part._split_positions[sp].index(pos) + 1,
            job=job_key,
            artifact=part.folder(pos).name,
            attempt=att_name,
            attempt_number=att_num,
            retry=states[pos] == 'failed',
            fork_proof_mandatory=mandatory,
            require_fork_replay=req_forks,
            job_spec={k: job[k] for k in ('split', 'family', 'seed', 'opponent', 'reverse', 'seat', 'against')},
        ))

    return tasks


def _export_room(coord, path, size, entries):
    """Reserve space on the destination filesystem, which may differ from the desk."""
    while not path.exists():
        entries += 1
        path = path.parent
    if coordinator._disk_free(path) < coord.limits.disk + size + (entries+2)*guard.block(path):
        raise guard.Paused('low-disk')
    free = coordinator._inodes_free(path)
    if free is not None and free < coordinator.INODE_RESERVE + entries:
        raise guard.Paused('low-inodes')


def _export_plan(coord, specs, records, live, batch):
    """Freeze even count/skip selections before issuing leases. A plan by itself leases nothing."""
    part, desk = coord.part, coord.desk
    protocol_mod, digest = part.source.protocol, part.source.digest
    batch_id = digest(dict(binding=part.binding(), packs=specs)) if batch else None
    plan_path = desk.folder/'export-batches'/f'{batch_id}.json'
    if batch and os.path.lexists(plan_path.parent):
        _plain(plan_path.parent, stat.S_ISDIR)
    plan = None
    if batch and plan_path.exists():
        plan, _ = _load_sealed(plan_path, protocol_mod)
        require(plan['batch_id'] == batch_id and len(plan['positions']) == len(specs), 'wrong export plan')
    existing = {}
    if batch:
        for r in records:
            if r.get('batch_id') == batch_id:
                index = r['batch_index']
                require(plan and index not in existing and 0 <= index < len(specs), 'inconsistent batch ledger')
                existing[index] = r

    leased = _leases(records, part.binding())
    active = _active_attempt_positions(desk)
    used = _attempt_numbers(desk, records)
    mandatory = _fork_proof_positions(part, live[0]['mode'])
    states, groups = {}, []
    for index, spec in enumerate(specs):
        record = existing.get(index)
        output = Path(spec['output'])
        if record:
            body = _check_authoritative_record_live(part, record, *live)
            tasks = body['tasks']
            if os.path.lexists(output):
                _read_task_pack(output, protocol_mod, record['task_seal'])
            else:
                require(record.get('export_pending') or record['state'] != 'open',
                        'previously exported task pack is missing, restore it or release its lease')
        else:
            require(not os.path.lexists(output), 'task pack output already exists')
            if plan:
                spec = dict(spec, positions=[p for p, _ in plan['positions'][index]], count=None, skip=0)
            tasks = _choose_tasks(part, leased, active, states, used, mandatory, **spec)
            leased.update({t['ordinal']: f'batch item {index}' for t in tasks})
        groups.append(tasks)
    positions = [[[t['ordinal'], t['attempt_number']] for t in tasks] for tasks in groups]
    if plan:
        require(plan['positions'] == positions, 'planned assignments changed, use a new export manifest')
    elif batch:
        plan = dict(batch_id=batch_id, positions=positions)
        _export_room(coord, desk.folder, len(json.dumps(plan, indent=1))+1024, 2)
        plan_path.parent.mkdir(exist_ok=True)
        _dump_sealed(plan_path, protocol_mod, plan)
        _sync_dir(plan_path.parent)
        _sync_dir(desk.folder)
    return batch_id, groups, existing


def _export_one(coord, spec, tasks, live, seq, batch_id, index, record):
    part, desk = coord.part, coord.desk
    reg, prof, prod = live
    protocol_mod, digest = part.source.protocol, part.source.digest
    output = Path(spec['output'])
    status = 'exported'
    if record:
        body = record['task_body']
        if record['state'] != 'open' or not record.get('export_pending'):
            status = 'duplicate' if record['state'] == 'open' else record['state']
        else:
            status = 'recovered'
    else:
        now = _utc_now()
        ttl = spec['ttl_hours']
        expires = _iso(now + timedelta(hours=ttl)) if ttl is not None else None
        core_id = digest(dict(study=part.binding()['study'], seq=seq,
                              tasks=[(t['ordinal'], t['job'], t['attempt_number']) for t in tasks]))
        body = dict(schema=TASK_SCHEMA, shard_id=f'shard-{seq:04}-{core_id[:12]}',
                    created_at=_iso(now), expires_at=expires, study_folder=part.home.name,
                    binding=part.binding(), registration=reg, protocol_digest=digest(part.frozen),
                    order_digest=digest(part.order), engine=deepcopy(part.frozen['plan']['engine']),
                    profile=prof, producer=prod, retry_failed=spec['retry_failed'], tasks=tasks)

    shard_id = body['shard_id']
    positions = [t['ordinal'] for t in tasks]
    splits = dict(Counter(t['split'] for t in tasks))
    forks = [t['ordinal'] for t in tasks if t['require_fork_replay']]
    if status in ('exported', 'recovered'):
        pending = None
        saved = False
        try:
            require(output.parent.resolve() == output.parent, 'task pack parent changed during export')
            if status == 'exported' or not os.path.lexists(output):
                files = {name: part.home/name for name in source.COPIES}
                size = sum(_plain(p, stat.S_ISREG).st_size for p in files.values())
                if batch_id:
                    _export_room(coord, output.parent, size+len(json.dumps(body, indent=1))+32768, 3)
                output.parent.mkdir(parents=True, exist_ok=True)
                pending = Path(mkdtemp(dir=output.parent, prefix='.shard-export-'))
                tar = _pack_tar(pending/TASK_TAR, files)
                if record:
                    require(tar == body['tar'], 'frozen task archive changed during recovery')
                body['tar'] = tar
                seal = _dump_sealed(pending/TASK_INDEX, protocol_mod, body)
                _read_task_pack(pending, protocol_mod, seal)
                _sync_dir(pending)
                if record:
                    require(seal == record['task_seal'], 'recovered task seal differs')
                else:
                    record = dict(schema=RECORD_SCHEMA, shard_id=shard_id, state='open',
                                  created_at=body['created_at'], expires_at=body['expires_at'],
                                  task_seal=seal, task_body=body, pending_result_seal=None, result_seal=None,
                                  imported_at=None, released_at=None, release_reason=None,
                                  published=[], waiting=[], accepted_files={})
                    if batch_id:
                        record.update(batch_id=batch_id, batch_index=index, export_pending=True)
            coord._alone()
            part.claim()
            _boundary(coord)
            if batch_id:
                _export_room(coord, desk.folder, 2*len(json.dumps(record, indent=1))+8192, 3)
            if status == 'exported':
                _save_record(desk, protocol_mod, record)
                saved = True
                _sync_dir(desk.folder)
            if pending:
                require(not os.path.lexists(output), 'task pack output appeared concurrently')
                os.rename(pending, output)
                pending = None
            _sync_dir(output.parent)
            if batch_id:
                _save_record(desk, protocol_mod, dict(record, export_pending=False))
            desk.add('shard_exported', shard_id=shard_id, task_seal=record['task_seal'],
                     positions=positions, splits=splits, require_fork_replay=forks, expires_at=body['expires_at'])
        except BaseException:
            if not batch_id and saved and pending is not None and pending.exists():
                _record_path(desk, shard_id).unlink(missing_ok=True)
            raise
        finally:
            # Never withdraw a lease after a possibly successful rename. The sealed record owns recovery.
            if pending is not None:
                shutil.rmtree(pending, ignore_errors=True)

    return dict(status=status, shard_id=shard_id, task_seal=record['task_seal'], output=str(output),
                study=part.binding()['study'], study_folder=part.home.name, count=len(tasks),
                positions=positions, splits=splits, require_fork_replay=forks, expires_at=body['expires_at'],
                producer_role=body['producer']['role'], proof_contract=body['producer']['proof_contract'],
                registration_gate=reg['gate'], binding=part.binding(), registration=reg, tasks=tasks)


def _export(part, select, packs, engine, profile, limits, launch, say, *, batch):
    _require_formal_part(part)
    require(isinstance(packs, list) and packs and all(isinstance(p, dict) for p in packs),
            'expected a non-empty list of export requests')
    coord = _make_coord(part, select, engine, profile, limits, launch, say)
    specs = [_export_spec(part, coord.desk, **p) for p in packs]
    if batch:
        require(all(s['ttl_hours'] is not None for s in specs), 'batch leases require an expiry')
    paths = {Path(s['output']) for s in specs}
    require(len(paths) == len(specs) and not any(paths.intersection(p.parents) for p in paths),
            'duplicate or nested task pack outputs')
    results = []
    try:
        history = _authoritative_prologue(coord, part)
    except (guard.Paused, OSError) as e:
        if not batch or not (isinstance(e, guard.Paused) or guard.full(e)):
            raise
        return dict(status='paused', stopped=getattr(e, 'why', 'no-space'), packs=[], resume_index=0)
    try:
        start = time.monotonic()
        live = _bindings(coord, profile)
        records = _load_records(coord.desk, part.source.protocol)
        seq = max((int(r['shard_id'].split('-')[1]) for r in records), default=0) + 1
        part.claim()
        coord._unmoved()
        batch_id, groups, existing = _export_plan(coord, specs, records, live, batch)
        require(seq + len(specs) - len(existing) <= 10000, 'shard number exceeds v1 range')
        planned = time.monotonic()
        for index, (spec, tasks) in enumerate(zip(specs, groups)):
            before = time.monotonic()
            if index:
                _boundary(coord)
            result = _export_one(coord, spec, tasks, live, seq, batch_id, index, existing.get(index))
            if not batch:
                return result
            seq += int(index not in existing)
            result['seconds'] = round(time.monotonic()-before, 6)
            results.append(result)
            _boundary(coord)
            coord.say(dict(stage='shard-export', index=index, shard_id=result['shard_id'],
                           status=result['status'], seconds=result['seconds']))
        return dict(status='exported', batch_id=batch_id, history=history, packs=results,
                    planning_seconds=round(planned-start, 6))
    except (guard.Paused, OSError) as e:
        if not batch or not (isinstance(e, guard.Paused) or guard.full(e)):
            raise
        return dict(status='paused', stopped=getattr(e, 'why', 'no-space'), history=history,
                    packs=results, resume_index=len(results))
    finally:
        coord.desk.close()


# --- 2. REMOTE ISOLATED RUNNER ---

def _remote_expected_files(t, stage):
    """Verify a remote worker attempt produced exactly the expected files (game + optional fork proof)."""
    split, art, job = t['split'], t['artifact'], t['job']
    there = {p.relative_to(stage).as_posix(): p for p in stage.rglob('*') if p.is_symlink() or not p.is_dir()}
    odd = sorted(k for k, p in there.items() if p.is_symlink() or not p.is_file())
    require(not odd, f'non-ordinary staged files: {", ".join(odd)}')
    non_copies = sorted(k for k in there if k not in source.COPIES)
    sched = f'reference/{split}/{source.SCHEDULE}'
    gdir = f'reference/{split}/games/{art}'
    played_set = {sched, *(f'{gdir}/{n}' for n in source.FILES)}
    fork_rel = f'pilot/{source.FOLDERS[FORKS]}/{job}.json.gz'
    if (stage/f'{gdir}/summary.json.gz').is_file():
        want = set(played_set)
        if t['require_fork_replay']:
            want.add(fork_rel)
        require(set(non_copies) == want,
                f'remote staged files mismatch for pos {t["ordinal"]}: got {non_copies}, expected {sorted(want)}')
        return 'played', sorted(want)
    failed = [k for k in non_copies if k.startswith(f'{gdir}/failed-') and k.endswith('.json.gz')]
    want = {sched, *failed}
    require(len(failed) == 1 and FAILED_RE.fullmatch(Path(failed[0]).name) is not None
            and set(non_copies) == want,
            f'remote staged files are neither a played game nor a single failure record for pos {t["ordinal"]}')
    return 'failed', sorted(want)


def run_shard(shard_dir, *, seal, engine, profile, work_dir, output, producer_root=OWN, producer=None,
              sheet=None, limits=None, max_games=None, max_minutes=None, launch=None, say=None,
              branch_parallel=False):
    """Remote host: run assigned tasks in isolated work_dir using worker.py and pack result bundle."""
    say = say or (lambda row: None)
    launch = launch or coordinator.LAUNCH
    limits = limits or coordinator.Limits()
    producer = producer if producer is not None else source.Source(producer_root)
    protocol_mod, archive, digest = producer.protocol, producer.archive, producer.digest
    remote_role = _producer_kind(producer)

    shard_dir = Path(shard_dir).absolute()
    work_dir = Path(work_dir).absolute()
    require(work_dir.resolve() == work_dir, 'unsafe shard work directory')
    output = Path(output).absolute()
    require(not os.path.lexists(output), 'result pack output already exists')
    _outside(output, shard_dir, work_dir)
    _outside(work_dir, shard_dir)

    # First verify the sealed task pack without writing anything.
    task_body, actual_seal = _read_task_pack(shard_dir, protocol_mod, seal)
    require(actual_seal == seal, 'task seal mismatch')

    # Strictly verify remote producer role & code match task binding before touching work_dir
    # (refuses current producer masquerading as earlier 52e5426e, and vice versa).
    want_prod = task_body['producer']
    require(remote_role == want_prod['role'],
            f'task pack belongs to {want_prod["role"]} producer ({want_prod.get("revision")}), not {remote_role}')
    require(producer.loop == want_prod['loop'],
            'remote checkout training/loop differs from task pack producer')
    if remote_role == 'earlier':
        require(producer.revision == want_prod['revision'] and producer.revision in source.EARLIER
                and not producer.changed and producer.loop == source.EARLIER[producer.revision]
                and want_prod['proof_contract'] == LEGACY_PROOF_CONTRACT,
                'remote earlier producer checkout does not exactly match task pack revision')
    else:
        require(want_prod['proof_contract'] == producer.proofs.SCHEMA,
                'task pack proof contract does not match current producer')
        if not want_prod['changed']:
            require(not producer.changed, 'remote checkout has uncommitted changes while task pack was clean')

    completed = {}
    started_at = time.monotonic()
    jobs_left = [t['ordinal'] for t in task_body['tasks']]
    budget = None
    peak = dict(workers=0)

    def pause(error):
        if not isinstance(error, guard.Paused) and not guard.full(error):
            raise error
        return dict(status='paused', stopped=getattr(error, 'why', 'no-space'), shard_id=task_body['shard_id'],
                    task_seal=actual_seal, work_dir=str(work_dir), output=None, result_seal=None,
                    completed=sorted(completed), remaining=[p for p in jobs_left if p not in completed],
                    started=budget.started if budget else 0, seconds=round(time.monotonic()-started_at, 3),
                    peak=peak, lost=[])

    room = space.RemoteSpace(work_dir, limits.disk)
    costs = room.costs
    metadata = sum(m['size'] for m in task_body['tar']['members'])
    room.bill['control'] = costs.folders(6+sum(not p.exists() for p in work_dir.parents))+costs.file(space.NOTE)*6
    if not (work_dir/'binding.json').exists():
        room.bill['unpack'] = costs.unpack(task_body['tar']['members'])
    try:
        room.check()
        work_dir.mkdir(parents=True, exist_ok=True)
        room.path = work_dir
        room.check()
        lock_handle = guard.lock(work_dir/'runner.lock')
    except (guard.Paused, OSError) as e:
        return pause(e)
    require(lock_handle is not None, f'another shard-run already uses {work_dir}')
    before_sig = None
    running = {}
    raw_write = archive.write
    token = ledger.remote_room.set(room)
    try:
        guard.idle_claims(work_dir/'claims', (t['job'] for t in task_body['tasks']), remote=True)
        archive.write = space.remote_archive_write(raw_write, room, work_dir/'writing.lock')
        # Bind work_dir to this exact shard_id & task_seal (supports seamless checkpoint resume!).
        meta_dir = work_dir/'meta'
        bound_path = work_dir/'binding.json'
        expected_bound = dict(shard_id=task_body['shard_id'], task_seal=actual_seal,
                              binding=task_body['binding'])
        if bound_path.exists():
            require(ledger.load(bound_path) == expected_bound,
                    f'{work_dir} belongs to another shard or task seal')
            for rel in source.COPIES:
                require((meta_dir/rel).is_file(), f'corrupt resume work_dir: missing {rel}')
        else:
            pending = Path(mkdtemp(dir=work_dir, prefix='.meta-'))
            try:
                _verify_tar(shard_dir/TASK_TAR, task_body['tar'],
                            allowed_fn=_task_bundle_allowed, extract_to=pending, room=room)
                room.check()
                if meta_dir.exists():
                    meta_dir.rename(work_dir/f'meta.lost-{time.monotonic_ns()}')
                pending.rename(meta_dir)
                ledger.dump(bound_path, expected_bound)
            finally:
                if pending.exists():
                    shutil.rmtree(pending, ignore_errors=True)
        room.bill.pop('unpack', None)

        # Verify protocol, order, committed sheet, engine, profile and every task item.
        inputs = Inputs(producer)
        frozen, order = inputs.remote(meta_dir, task_body['binding'], task_body['order_digest'])
        require(digest(frozen) == task_body['protocol_digest'] == task_body['binding']['study'],
                'protocol digest mismatch against task pack')
        require(digest(order) == task_body['order_digest'], 'order digest mismatch against task pack')
        require(order['code'] == task_body['binding']['code'] == task_body['producer']['code'],
                'order code mismatch against task pack')
        require(frozen['engine'] == digest(order['code']), 'frozen protocol engine differs from order code')
        if remote_role == 'current':
            require(producer.proofs.producer(frozen, order) == 'current',
                    'task pack study belongs to another producer, not current')
        require(frozen['plan'].get('engine') == task_body['engine'], 'engine identity mismatch')

        with inputs.sheets():
            found = producer.sheets.owner(frozen['plan'])
            require(found is not None, 'task pack plan is not a formal study of any committed sheet')
            if sheet is not None:
                require(digest(found[0]) == digest(inputs.sheet(sheet)),
                        'task pack plan does not belong to the given committed sheet')
        owner_sheet, owner_cell, owner_mode = found
        reg = task_body['registration']
        require(owner_sheet['name'] == reg['sheet_name'] and digest(owner_sheet) == reg['sheet_digest']
                and owner_cell == reg['cell'] and owner_mode == reg['mode']
                and reg['study'] == task_body['binding']['study'],
                'task pack registration does not match committed formal sheet')
        require(digest(frozen['plan']) == digest(producer.sheets.formal(owner_sheet, owner_cell, owner_mode)),
                'task pack plan differs from committed formal variant')

        engine_resolved = str(Path(engine).resolve())
        profile_resolved = str(Path(profile).absolute())
        with inputs.reference(profile_resolved):
            prof_found = _check_profile(protocol_mod, frozen, profile_resolved, inputs=inputs)
            require(prof_found == task_body['profile'], 'remote profile does not match task pack')
            producer.pilot.reference.use_engine(engine_resolved)
            study = producer.pilot.reference.build(frozen['plan'], profile_resolved)
        require(study.id == task_body['binding']['study'] and digest(study.frozen) == task_body['protocol_digest'],
                'rebuilt study differs from frozen task pack protocol')
        require(producer.pool.build_id() == task_body['binding']['code'],
                'remote engine/producer build_id differs from task pack code')

        jobs = producer.pilot._jobs(frozen)
        keys = [digest(j) for j in jobs]
        require(order['jobs'] == keys, 'order jobs differ from protocol jobs')
        split_positions = {s: [i for i, j in enumerate(jobs, 1) if j['split'] == s] for s in SPLITS}
        for t in task_body['tasks']:
            pos = t['ordinal']
            require(1 <= pos <= len(jobs), f'ordinal {pos} out of range')
            job = jobs[pos - 1]
            require(job['split'] == t['split'] and t['split'] in SPLITS
                    and split_positions[t['split']].index(pos) + 1 == t['split_ordinal']
                    and keys[pos - 1] == t['job'],
                    f'task {pos} does not match frozen formal schedule')
            for k, v in t['job_spec'].items():
                require(job.get(k) == v, f'task {pos} job_spec differs in {k}')
            run_tmp = producer.tool.Experiment(study, work_dir/'unused-base')
            opts = producer.proof.planned_options(run_tmp, t['split'])
            expected_art = digest(dict(pool=frozen['pool'], job=job, options=opts))
            require(t['artifact'] == expected_art, f'task {pos} artifact mismatch')

        # Open remote append-only log inside work_dir (strictly local to remote; never imported by authority).
        log_path = work_dir/'events.jsonl'
        log = open(log_path, 'ab')

        def log_event(event, **facts):
            row = dict(time=_iso(_utc_now()), event=event, shard_id=task_body['shard_id'], **facts)
            room.check()
            log.write(json.dumps(row, sort_keys=True, allow_nan=False).encode() + b'\n')
            log.flush()
            os.fsync(log.fileno())

        signals = [0]

        def on_signal(*_):
            signals[0] += 1

        before_sig = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
        budget = producer.tool.Budget(max_games, max_minutes)
        begun = time.monotonic()
        peak = dict(workers=0, together=0, one=0, coordinator=0, total_rss=0, threads=0,
                    memory_left=guard.memory(), disk_left=coordinator._disk_free(work_dir))
        processor = 0.0
        split_run = bool(branch_parallel and limits.workers >= 2)
        active, broken, degraded = {}, set(), set()
        activity = shard_branch.Activity()
        reused_units = 0
        halt = None
        lost = []
        completed = {}  # ordinal -> (attempt_folder, state, rel_files)
        tasks_by_pos = {t['ordinal']: t for t in task_body['tasks']}
        task_order = [t['ordinal'] for t in task_body['tasks']]
        attempts_root = work_dir/'attempts'
        attempts_root.mkdir(parents=True, exist_ok=True)
        claims_root = work_dir/'claims'
        claims_root.mkdir(parents=True, exist_ok=True)

        def _check_completed_attempt(t, folder):
            att = ledger.Attempt(folder)
            if att.result is None:
                return None
            require(att.task.get('kind') == worker.SHARD_GAME
                    and att.task.get('shard_id') == task_body['shard_id']
                    and att.task.get('position') == t['ordinal']
                    and att.task.get('job') == t['job']
                    and att.task.get('binding') == task_body['binding']
                    and att.task.get('require_fork_replay') == t['require_fork_replay']
                    and att.result.get('job') == t['job'],
                    f'corrupt or mismatched remote attempt {folder.name}')
            bad = att.changed()
            require(not bad, f'remote staged files changed in {folder.name}: {", ".join(bad)}')
            state, expected_rels = _remote_expected_files(t, att.stage)
            require(sorted(att.files) == expected_rels,
                    f'remote result files mismatch in {folder.name}')
            return state, expected_rels

        try:
            log_event('start', workers=limits.workers, count=len(task_order),
                      max_games=max_games, max_minutes=max_minutes)

            # Recover any already-finished tasks in work_dir (disconnect/timeout resume).
            for pos in task_order:
                t = tasks_by_pos[pos]
                folder = attempts_root/t['attempt']
                require(not folder.is_symlink(), 'symlinked remote attempt')
                if (folder/'task.json').is_file():
                    res = _check_completed_attempt(t, folder)
                    if res is not None:
                        completed[pos] = (folder, res[0], res[1])
                        log_event('recovered', position=pos, attempt=folder.name, state=res[0])

            def has_room():
                nonlocal halt
                avail = coordinator._disk_free(work_dir)
                peak['disk_left'] = min(peak['disk_left'], avail)
                room.check()
                slots = guard.cpu_slots()
                if slots < limits.workers:
                    degraded.add('cpu')
                if len(running) >= slots:
                    if not running:
                        halt = 'low-cpu'
                    return False
                for w in running.values():
                    w.watch()
                owed = sum(max(0, limits.worker - w.now) for w in running.values())
                free = guard.memory()
                peak['memory_left'] = min(peak['memory_left'], free)
                if free >= limits.reserve + limits.worker + owed:
                    return True
                degraded.add('memory')
                if not running:
                    halt = 'low-memory'
                return False

            def start_one(pos):
                t = tasks_by_pos[pos]
                base_folder = attempts_root/t['attempt']
                guard.idle_claims(claims_root, [t['job']], remote=True)
                room.bill[pos] = room.game(frozen, t, split_run, metadata)
                room.check()
                # Only split attempts have independently checked checkpoints.
                resume = (split_run and (base_folder/'task.json').is_file()
                          and ledger.load(base_folder/'task.json').get('branch_parallel') is True)
                if base_folder.exists() and not resume:
                    idx = 1
                    while (attempts_root/f'{t["attempt"]}.lost-{idx}').exists():
                        idx += 1
                    base_folder.rename(attempts_root/f'{t["attempt"]}.lost-{idx}')
                (base_folder/'tmp').mkdir(parents=True, exist_ok=resume)
                claim_path = claims_root/f'shard-game-{t["job"]}.lock'
                payload = dict(
                    kind=worker.SHARD_GAME,
                    shard_id=task_body['shard_id'],
                    position=pos,
                    split=t['split'],
                    job=t['job'],
                    require_fork_replay=t['require_fork_replay'],
                    binding=task_body['binding'],
                    meta=str(meta_dir),
                    engine=engine_resolved,
                    profile=profile_resolved,
                    producer=str(producer.root),
                    source=producer.describe(),
                    parent=os.getpid(),
                    claim=str(claim_path),
                )
                if split_run:
                    payload.update(branch_parallel=True, task_seal=actual_seal)
                if resume:
                    old = ledger.load(base_folder/'task.json')
                    require(digest(dict(old, parent=payload['parent'])) == digest(payload),
                            'changed shard attempt on resume')
                    # A crash during assembly may leave a partial file or a proof without the
                    # final report. Rebuild only the stage, from the checked individual runs.
                    if (base_folder/'study').exists():
                        (base_folder/'study').rename(base_folder/f'study.lost-{time.monotonic_ns()}')
                else:
                    ledger.dump(base_folder/'task.json', payload)
                if split_run:
                    part = shard_branch.RemotePart(producer, study, frozen, order, base_folder/'study')
                    active[pos] = shard_branch.RemoteGame(part, base_folder, payload)
                    advance(pos)
                else:
                    start_worker(ledger.Attempt(base_folder))

            def start_worker(att):
                folder, pos = att.folder, att.task['position']
                unit = shard_branch.piece_name(att.task)
                require((pos, unit) not in running, 'duplicate running shard task')
                room.check()
                env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(folder/'tmp'),
                           AOE_SHARD_DISK_FLOOR=str(limits.disk),
                           **dict.fromkeys(guard.THREADS, '1'))
                with open(folder/'worker.log', 'ab') as wlog:
                    proc = subprocess.Popen([*launch, str(folder/'task.json')],
                                            stdin=subprocess.DEVNULL, stdout=wlog, stderr=wlog,
                                            env=env, start_new_session=True)
                running[pos, unit] = coordinator.Worker(att, proc)
                peak['workers'] = max(peak['workers'], len(running))
                row = dict(position=pos, attempt=tasks_by_pos[pos]['attempt'], job=att.task['job'],
                           pid=proc.pid, unit=unit)
                log_event('started', **row)
                say(dict(stage='shard-started', shard_id=task_body['shard_id'], **row))

            def finish(pos, folder, **facts):
                res = _check_completed_attempt(tasks_by_pos[pos], folder)
                require(res is not None, f'worker left incomplete result for pos {pos}')
                completed[pos] = (folder, res[0], res[1])
                room.bill.pop(pos, None)
                log_event('completed', position=pos, attempt=folder.name, state=res[0], **facts)
                say(dict(stage='shard-completed', shard_id=task_body['shard_id'], position=pos, state=res[0]))

            def advance(pos):
                nonlocal halt, reused_units
                state = active[pos]
                if state.parent and not state.inflight and not state.ready:
                    room.check(room.assembly(state.folder))
                else:
                    room.check()
                if pos not in broken and state.advance():
                    finish(pos, state.folder, reused=state.reused)
                    reused_units += state.reused
                    del active[pos]

            while True:
                room.check()
                # Reap finished workers.
                for (pos, unit), w in sorted(list(running.items())):
                    ended = w.ended()
                    if ended is None:
                        continue
                    del running[pos, unit]
                    code_rc, proc_s = ended
                    if code_rc in worker.SPACE_EXIT.values():
                        raise guard.Paused(next(k for k, v in worker.SPACE_EXIT.items() if v == code_rc))
                    processor += proc_s
                    peak['one'] = max(peak['one'], w.peak)
                    folder = w.attempt.folder
                    facts = activity.record(folder, w.attempt.task, w.process.pid, proc_s)
                    facts.update(pid=w.process.pid, exit=code_rc, peak=w.peak, threads=w.threads,
                                 processor_seconds=round(proc_s, 6), seconds=round(time.monotonic()-w.begun, 6))
                    if not w.why and code_rc == 0 and (folder/'result.json').is_file():
                        if split_run:
                            active[pos].accept(w.attempt)
                            log_event('piece_done', position=pos, **facts)
                        else:
                            finish(pos, folder, **facts)
                    else:
                        broken.add(pos)
                        err = folder/'error.json'
                        why = w.why or 'worker-error' if err.is_file() or w.why else 'worker-died'
                        extra = ledger.load(err) if err.is_file() else {}
                        row = dict(position=pos, attempt=folder.name, why=why, **facts, **extra)
                        lost.append(row)
                        halt = halt or why
                        log_event('lost', **row)
                        say(dict(stage='shard-lost', shard_id=task_body['shard_id'], **row))

                for pos in list(active):
                    advance(pos)

                # Only admission of a new game charges the budget. Finish already admitted
                # games, including their remote proofs, even when max-games was reached.
                while True:
                    if signals[0] and not halt:
                        halt = 'signal'
                    if signals[0] > 1:
                        for w in running.values():
                            w.kill('signal')
                    if halt or len(running) >= limits.workers:
                        break
                    ready = next((g for g in active.values() if g.ready), None)
                    if ready is not None:
                        if not has_room():
                            break
                        start_worker(ready.take())
                        continue
                    busy = {p for p, _ in running}
                    free_pos = next((p for p in task_order if p not in completed and p not in active
                                     and p not in busy), None)
                    if free_pos is None or budget.why or not has_room() or budget():
                        break
                    start_one(free_pos)

                if not running:
                    break

                # Measure resources & enforce per-job timeout.
                activity.sample(running.values())
                for w in running.values():
                    w.watch()
                    if time.monotonic() - w.begun > 60 * limits.job_minutes:
                        w.kill('timeout')
                mine, free = guard.usage(os.getpid())[1], guard.memory()
                together = sum(w.now for w in running.values())
                peak.update(
                    together=max(peak['together'], together),
                    one=max([peak['one'], *(w.peak for w in running.values())]),
                    threads=max([peak['threads'], *(w.threads for w in running.values())]),
                    coordinator=max(peak['coordinator'], mine),
                    total_rss=max(peak['total_rss'], mine + together),
                    memory_left=min(peak['memory_left'], free),
                    disk_left=min(peak['disk_left'], coordinator._disk_free(work_dir)),
                )
                if free < limits.reserve / 2 and (split_run or len(running) > 1):
                    running[max(running)].kill('low-memory')
                time.sleep(coordinator.POLL)

            remaining = [p for p in task_order if p not in completed]
            seconds = round(time.monotonic() - begun, 3)
            why_stop = halt or budget.why
            measured = dict(branch_parallel=split_run, activity=activity.report(),
                            reused_units=reused_units+sum(g.reused for g in active.values()),
                            degradation_reasons=sorted(degraded))
            if remaining:
                out = dict(
                    status='incomplete',
                    shard_id=task_body['shard_id'],
                    task_seal=actual_seal,
                    work_dir=str(work_dir),
                    output=None,
                    result_seal=None,
                    completed=sorted(completed),
                    remaining=remaining,
                    lost=lost,
                    started=budget.started,
                    stopped=why_stop,
                    seconds=seconds,
                    processor_seconds=round(processor, 3),
                    peak=peak, **measured,
                )
                log_event('end', **{k: out[k] for k in ('status', 'completed', 'remaining', 'stopped', 'seconds')})
                return out

            # All tasks finished: pack sealed result bundle atomically into output.
            files_map = {}
            items = []
            for pos in task_order:
                t = tasks_by_pos[pos]
                folder, state, rels = completed[pos]
                # Re-verify attempt bytes right before packing.
                res = _check_completed_attempt(t, folder)
                require(res == (state, rels), f'attempt {folder.name} changed before packing')
                prefix = _expected_item_prefix(t)
                for rel in rels:
                    files_map[f'{prefix}/{rel}'] = folder/'study'/rel
                items.append(dict(
                    ordinal=t['ordinal'],
                    split=t['split'],
                    split_ordinal=t['split_ordinal'],
                    job=t['job'],
                    artifact=t['artifact'],
                    attempt=t['attempt'],
                    state=state,
                    require_fork_replay=t['require_fork_replay'],
                    files=rels,
                ))

            result_room = _result_room(output, files_map, task_body, items, limits.disk)
            output.parent.mkdir(parents=True, exist_ok=True)
            result_room.check()
            pending = Path(mkdtemp(dir=output.parent, prefix='.shard-result-'))
            try:
                result_room.bill.pop('folders')
                result_room.check()
                tar_meta = _pack_tar(pending/RESULT_TAR, files_map, room=result_room)
                result_body = dict(
                    schema=RESULT_SCHEMA,
                    shard_id=task_body['shard_id'],
                    task_seal=actual_seal,
                    study_folder=task_body['study_folder'],
                    binding=task_body['binding'],
                    registration=task_body['registration'],
                    engine=task_body['engine'],
                    profile=task_body['profile'],
                    producer=task_body['producer'],
                    complete=True,
                    items=items,
                    tar=tar_meta,
                )
                result_room.bill['index'] = result_room.costs.file(len(json.dumps(
                    _sealed(protocol_mod, result_body), sort_keys=True, indent=1).encode()))
                result_room.check()
                result_seal = _dump_sealed(pending/RESULT_INDEX, protocol_mod, result_body)
                result_room.bill.pop('index')
                # Self-verify result pack before publishing output.
                by_prefix = {_expected_item_prefix(t): t for t in task_body['tasks']}
                _verify_tar(pending/RESULT_TAR, tar_meta, allowed_fn=_result_member_allowed(by_prefix))
                result_room.check()
                room.check()
                if signals[0]:
                    raise guard.Paused('signal')
                require(not os.path.lexists(output), 'result pack output appeared concurrently')
                os.rename(pending, output)
            except BaseException:
                shutil.rmtree(pending, ignore_errors=True)
                raise

            played_pos = [it['ordinal'] for it in items if it['state'] == 'played']
            failed_pos = [it['ordinal'] for it in items if it['state'] == 'failed']
            forks_pos = [it['ordinal'] for it in items if it['state'] == 'played' and it['require_fork_replay']]
            out = dict(
                status='completed',
                shard_id=task_body['shard_id'],
                task_seal=actual_seal,
                result_seal=result_seal,
                work_dir=str(work_dir),
                output=str(output),
                completed=task_order,
                played=played_pos,
                failed=failed_pos,
                forks_replayed=forks_pos,
                remaining=[],
                lost=lost,
                started=budget.started,
                stopped=why_stop,
                seconds=seconds,
                processor_seconds=round(processor, 3),
                peak=peak, **measured,
            )
            try:
                log_event('end', status='completed', result_seal=result_seal, completed=task_order, seconds=seconds)
            except (guard.Paused, OSError) as e:
                if not isinstance(e, guard.Paused) and not guard.full(e):
                    raise
                out['noted'] = False  # the verified result already has its final name
            return out
        finally:
            for w in running.values():
                w.kill('runner-stopped')
                w.process.wait()
            if before_sig is not None:
                for s, old in before_sig.items():
                    signal.signal(s, old)
            log.close()
    except (guard.Paused, OSError) as e:
        return pause(e)
    finally:
        archive.write = raw_write
        ledger.remote_room.reset(token)
        lock_handle.close()


# --- 3. AUTHORITATIVE IMPORT & ORDERED PUBLICATION ---

def _check_authoritative_record_live(part, record, live_reg, live_prof, live_prod):
    """Cross-check an authoritative shard record against the live study on disk."""
    body = _validate_task_body(record['task_body'])
    digest = part.source.digest
    rec_prod = body['producer']
    require(record['task_seal'] == digest(body)
            and body['study_folder'] == part.home.name
            and body['binding'] == part.binding()
            and body['registration'] == live_reg
            and body['protocol_digest'] == digest(part.frozen)
            and body['order_digest'] == digest(part.order)
            and body['engine'] == part.frozen['plan']['engine']
            and body['profile'] == live_prof
            and rec_prod['role'] == live_prod['role']
            and rec_prod['proof_contract'] == live_prod['proof_contract']
            and rec_prod['code'] == live_prod['code']
            and rec_prod['loop'] == live_prod['loop']
            and rec_prod['siege'] == live_prod['siege']
            and (live_prod['role'] != 'earlier' or rec_prod.get('revision') == live_prod['revision']),
            'shard record does not match the live authoritative study registration or code')
    fork_mandatory = _fork_proof_positions(part, live_reg['mode'])
    for t in body['tasks']:
        pos = t['ordinal']
        require(1 <= pos <= len(part.jobs), f'ordinal {pos} out of range')
        job = part.jobs[pos - 1]
        sp = job['split']
        require(sp in SPLITS and t['split'] == sp
                and part._split_positions[sp].index(pos) + 1 == t['split_ordinal']
                and part.keys[pos - 1] == t['job']
                and part.folder(pos).name == t['artifact']
                and t['fork_proof_mandatory'] == (pos in fork_mandatory)
                and (not t['fork_proof_mandatory'] or t['require_fork_replay']),
                f'shard record task {pos} diverges from live frozen schedule')
        for k, v in t['job_spec'].items():
            require(job.get(k) == v, f'shard record task {pos} job_spec differs in {k}')
    return body


def _verify_duplicate_intact(coord, part, record):
    """Verify every accepted file recorded for an already-imported shard still lies intact on disk."""
    accepted = record.get('accepted_files') or {}
    archive, digest = part.source.archive, part.source.digest
    for pos_str, entry in accepted.items():
        pos = int(pos_str)
        split = part.jobs[pos - 1]['split']
        sched_rel = f'reference/{split}/{source.SCHEDULE}'
        att_folder = coord.desk.folder/'attempts'/entry['attempt']
        game_files = entry['files']
        for rel, expected_desc in game_files.items():
            home_p = part.home/rel
            stage_p = att_folder/'study'/rel
            if home_p.is_file():
                if ledger.describe(home_p) != expected_desc:
                    require(rel == sched_rel and digest(archive.read(home_p)) == part.schedule_digest(split),
                            f'accepted file changed in study: {rel}')
            elif stage_p.is_file():
                require(ledger.describe(stage_p) == expected_desc,
                        f'accepted staged file changed: {rel}')
            else:
                raise ValueError(f'accepted file missing for already-imported position {pos}: {rel}')
        p_att = entry.get('proof_attempt') or entry.get('fork_attempt')
        if p_att:
            p_rel = entry.get('proof_file') or entry.get('fork_file')
            p_desc = entry.get('proof_desc') or entry.get('fork_desc')
            p_home = part.home/p_rel
            p_stage = coord.desk.folder/'attempts'/p_att/'study'/p_rel
            if p_home.is_file():
                require(ledger.describe(p_home) == p_desc,
                        f'accepted proof changed in study: {p_rel}')
            elif p_stage.is_file():
                require(ledger.describe(p_stage) == p_desc,
                        f'accepted staged proof changed: {p_rel}')
            else:
                raise ValueError(f'accepted proof missing for position {pos}: {p_rel}')


def _materialize_attempt(desk, attempt_name, task_payload, stage_src, rel_files, *, allow_existing=False):
    """Commit verified files into desk/attempts/<attempt_name>/ with result.json written atomically last."""
    folder = desk.folder/'attempts'/attempt_name
    if folder.exists():
        require(allow_existing, f'attempt folder already exists: {attempt_name}')
        existing = ledger.Attempt(folder)
        if existing.result is not None:
            require(existing.task.get('job') == task_payload['job']
                    and existing.task.get('position') == task_payload['position']
                    and existing.task.get('kind') == task_payload['kind']
                    and existing.task.get('shard_id') == task_payload['shard_id']
                    and existing.task.get('binding') == task_payload['binding']
                    and existing.files == rel_files,
                    f'conflicting existing attempt folder: {attempt_name}')
            return existing
        shutil.rmtree(folder)

    pending = desk.folder/'attempts'/f'.pending-{attempt_name}-{os.getpid()}'
    if pending.exists():
        shutil.rmtree(pending)
    try:
        (pending/'tmp').mkdir(parents=True)
        stage_dst = pending/'study'
        for name in source.COPIES:
            src = stage_src/name
            if src.is_file():
                dst = stage_dst/name
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.link(src, dst)
        for rel in sorted(rel_files):
            src = stage_src/rel
            dst = stage_dst/rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
            require(ledger.describe(dst) == rel_files[rel], f'file changed while staging attempt: {rel}')
        ledger.dump(pending/'task.json', task_payload)
        ledger.dump(pending/'result.json', dict(
            job=task_payload['job'], kind=task_payload['kind'], files=rel_files, seconds=0.0))
        for directory, _, _ in os.walk(pending, topdown=False):
            _sync_dir(directory)
        os.rename(pending, folder)
        return ledger.Attempt(folder)
    except BaseException:
        shutil.rmtree(pending, ignore_errors=True)
        raise


def _drain_ordered_publication(coord, part, touched_splits, *, shard_id, newly_verified_rows=None,
                               newly_retry_positions=(), room=None):
    """Publish staged verified game attempts (and paired authoritative proofs) strictly in frozen split order."""
    newly_verified_rows = newly_verified_rows or {}
    retry_set = set(newly_retry_positions)
    rows = ledger.events(coord.desk.folder)[0]
    closed = {r['attempt'] for r in rows if r['event'] in ('published', 'refused', 'superseded')}

    game_waiting = {}   # pos -> Attempt
    proof_waiting = {}  # pos -> {role: Attempt}
    other_shards, interrupted = {}, set()
    for a in coord.desk.attempts(skip_closed=closed):
        if a.result is None or a.folder.name in closed:
            continue
        owner = a.task.get('shard_id')
        if owner and owner != shard_id:
            # A killed import may have staged only its game, without the matching proof.
            if owner not in other_shards:
                other_shards[owner] = _load_record_file(_record_path(coord.desk, owner), part.source.protocol)
            if other_shards[owner]['state'] != 'imported':
                interrupted.add(a.task['position'])
                continue
            entry = other_shards[owner]['accepted_files'].get(str(a.task['position']))
            require(entry is not None, 'staged attempt missing from authoritative shard record')
            if a.task['kind'] == GAME:
                require(a.folder.name == entry['attempt'] and a.files == entry['files'],
                        'staged game differs from authoritative shard record')
            else:
                require(a.folder.name == (entry.get('proof_attempt') or entry.get('fork_attempt'))
                        and a.files == {(entry.get('proof_file') or entry.get('fork_file')):
                                        entry.get('proof_desc') or entry.get('fork_desc')},
                        'staged proof differs from authoritative shard record')
        if not coord._ours(a):
            continue
        pos, kind = a.task['position'], a.task['kind']
        if kind == GAME:
            if a.installed(part.home, describe=coord.evidence.describe_path):
                coord._published(a, recovered=True)
                closed.add(a.folder.name)
                continue
            if part.state(pos) == 'played':
                coord.desk.add('superseded', kind=GAME, position=pos, attempt=a.folder.name, files=a.files)
                closed.add(a.folder.name)
                continue
            require(pos not in game_waiting, f'duplicate unclosed staged game attempt for position {pos}')
            game_waiting[pos] = a
        elif kind in (PARENT, FORKS):
            if part.state(pos) == 'played' and a.installed(part.home, describe=coord.evidence.describe_path):
                coord._published(a, recovered=True)
                closed.add(a.folder.name)
                continue
            if part.state(pos) == 'played' and part.proved(pos, kind, describe=coord.evidence.describe_path):
                coord.desk.add('superseded', kind=kind, position=pos, attempt=a.folder.name, files=a.files)
                closed.add(a.folder.name)
                continue
            by_role = proof_waiting.setdefault(pos, {})
            require(kind not in by_role, f'duplicate unclosed staged {kind} proof attempt for position {pos}')
            by_role[kind] = a

    published_games = []
    published_fork_proofs = []
    published_parent_proofs = []
    closed_splits = []

    def _publish_proofs_for(pos):
        by_role = proof_waiting.pop(pos, None)
        if not by_role:
            return
        for role in (PARENT, FORKS):
            pa = by_role.get(role)
            if pa is None:
                continue
            install_proof_attempt(coord, part, pos, role, pa)
            if role == FORKS:
                published_fork_proofs.append(pos)
            else:
                published_parent_proofs.append(pos)

    for sp in SPLITS:
        if sp not in touched_splits:
            continue
        for pos in part._split_positions[sp]:
            if pos in interrupted:
                break  # even a visible summary may be waiting for its own import to resume its proof
            cur_state = part.state(pos)
            if cur_state == 'played':
                if room is not None and pos in proof_waiting:
                    room.check()
                # If a paired authoritative proof was waiting for an already-played game (e.g., crash recovery), publish it.
                _publish_proofs_for(pos)
                continue
            if cur_state == 'failed' and pos not in retry_set and pos not in game_waiting:
                continue
            if pos not in game_waiting:
                # Strict frozen split order: stop publishing later positions in this split until this gap is settled!
                break

            if room is not None:
                room.check()                        # before a game, never between the files of one
            ga = game_waiting.pop(pos)
            part.claim()
            coord._unchanged(ga)
            _boundary(coord)
            # Re-verify any previously waiting attempt recovered from an earlier out-of-order import.
            if pos in newly_verified_rows:
                row = newly_verified_rows[pos]
            else:
                row = part.check_game(pos, ga.stage, ga.files)

            if row['state'] == 'played' and ga.task.get('shard_id'):
                require(pos in proof_waiting, f'missing paired staged proof for position {pos}')
                for proof in proof_waiting[pos].values():
                    coord._unchanged(proof)
            home = part.home
            names = sorted(ga.files, key=lambda n: [r in Path(n).name for r in coordinator.RANK].index(True))
            for name in names:
                if (home/name).exists():
                    coord._same(ga.stage/name, home/name)
            for name in names:
                if name == names[-1]:
                    for other in names[:-1]:
                        coord._same(ga.stage/other, home/other)
                coord._link(ga.stage/name, home/name)
                coord._same(ga.stage/name, home/name)

            coord._published(ga, verified_row=row)
            published_games.append(pos)
            coord.say(dict(stage='published', kind=GAME, position=pos, job=part.keys[pos - 1],
                           **({k: row[k] for k in ('state', 'status', 'ending') if k in row} if row else {})))

            # Immediately publish paired verified authoritative proof(s) if present and game is now played.
            if part.state(pos) == 'played':
                _publish_proofs_for(pos)
            if room is not None:
                room.paid('place', room.place_cost.get(pos, room.costs.none))
                room.done('study')

        # Close partition once all positions of this split are played.
        if (not interrupted.intersection(part._split_positions[sp])
                and not (part.home/'reference'/sp/'counts.json.gz').is_file()
                and all(part.state(p) == 'played' for p in part._split_positions[sp])):
            if room is not None:
                room.check()
                room.paid('close', room.split_cost.get(sp, room.costs.none))
            coord._close_partition(sp)
            closed_splits.append(sp)

    waiting_games = sorted(game_waiting)
    return published_games, published_fork_proofs, published_parent_proofs, waiting_games, closed_splits


def waiting_proofs(desk, part):
    """{position: {role: Attempt}} of proofs that shard-import verified and staged here and the study lacks.

    The authority is this desk's own record of the finished import, never the folder of the attempt alone.
    """
    accepted = {}
    for rec in _load_records(desk, part.source.protocol):
        if rec['state'] == 'imported' and rec['task_body'].get('binding') == part.binding():
            for pos, entry in (rec.get('accepted_files') or {}).items():
                if entry.get('proof_attempt'):
                    accepted[entry['proof_attempt']] = (int(pos), entry)
    if not accepted:
        return {}
    closed = {r['attempt'] for r in ledger.events(desk.folder)[0] if r['event'] in ('published', 'refused', 'superseded')}
    out = {}
    for name, (pos, entry) in sorted(accepted.items()):
        folder = desk.folder/'attempts'/name
        if name in closed or not (folder/'task.json').is_file():
            continue
        a, role = ledger.Attempt(folder), entry['proof_role']
        require(a.result is not None and a.task['kind'] == role and a.task['position'] == pos
                and a.task['binding'] == part.binding() and a.task['job'] == part.keys[pos-1] == a.result.get('job')
                and a.files == {entry['proof_file']: entry['proof_desc']},
                f'staged proof {name} differs from the record of its import')
        out.setdefault(pos, {})[role] = a
    return out


def install_proof_attempt(coord, part, position, role, proof_attempt):
    """Install one authoritative verified proof attempt (PARENT or FORKS) into part.home without overwriting."""
    require(role in (PARENT, FORKS), f'unknown proof role: {role}')
    part.claim()
    coord._unchanged(proof_attempt)
    _boundary(coord)
    expected_rel = part.proof_path(position, role).as_posix()
    require(list(proof_attempt.files) == [expected_rel]
            and part.proved(position, role, proof_attempt.stage),
            f'staged {role} proof is invalid for position {position}')
    staged = proof_attempt.stage/expected_rel
    final = part.home/expected_rel
    if final.exists():
        coord._same(staged, final)
    coord._link(staged, final)
    coord._same(staged, final)
    if part.history is not None:
        part.history.published(proof_attempt.files)
    # Record proof in events.jsonl and drop duplicate hardlink.
    coord.desk.add('published', kind=role, position=position,
                   attempt=proof_attempt.folder.name, files=proof_attempt.files)
    coord._drop(proof_attempt)
    coord.say(dict(stage='published', kind=role, position=position, job=part.keys[position - 1]))


# --- replays that are done while their import is not ---

def _receipts(desk, shard_id, seal):
    """Folder of finished replays of one result pack. It lies beside the attempts and is never one of them."""
    return desk.folder/RECEIPTS_DIR/f'{shard_id}-{seal[:16]}'


def _verifier():
    """Digest of the code that judges a replay. A receipt of other code is worth nothing."""
    h = sha256()
    for p in sorted(Path(__file__).parent.glob('*.py')):
        h.update(p.name.encode()+b'\0'+p.read_bytes()+b'\0')
    return h.hexdigest()


def _wanted_proof(part, t, read):
    """(whether the forks are replayed too, role, the only proof) of a played game, from its own documents.

    read(name, seal) opens one of its files, in a stage or in the verified archive.
    """
    pos = t['ordinal']
    summary_doc = read('summary.json.gz', None)
    require(isinstance(summary_doc, dict) and set(summary_doc) == SUMMARY_KEYS, f'unexpected summary fields at pos {pos}')
    ev_doc = read('evidence.json.gz', summary_doc['evidence'])
    require(isinstance(ev_doc, dict) and set(ev_doc) == EVIDENCE_KEYS, f'unexpected evidence fields at pos {pos}')
    stored_rec = read('recording.json.gz', summary_doc['recording'])
    branches = _needs_fork_replay(t['require_fork_replay'], summary_doc, ev_doc, stored_rec, part.options(t['split']))
    role = FORKS if branches else PARENT
    return branches, role, expected_proof(
        part.source, part.frozen, part.order, part.jobs[pos-1], summary_doc, role, ev_doc)


def _receipt_facts(coord, t, game_files, branches, role, proof_digest, seal, verifier):
    """Raw pack seal plus the authoritative schedule (its transport encoding may differ)."""
    return dict(schema=RECEIPT_SCHEMA, result_seal=seal, position=t['ordinal'], job=t['job'],
                require_fork_replay=t['require_fork_replay'], binding=coord.part.binding(),
                source=coord.task['source'], verifier=verifier,
                audit=(coord.part.history.replay_scope if coord.part.history else
                       cache._digest([str(coord.desk.folder.absolute()), coord.part.order, coord.part.sheet])),
                files=game_files,
                replay_branches=branches, proof_role=role, proof_digest=proof_digest)


def _own_replays(desk, digest=cache._digest):
    """Finished local replays. A split receipt also needs its complete original journal group."""
    own, pieces = {}, {}
    for row in ledger.events(desk.folder)[0]:
        if row.get('ok') is not True or row.get('event') not in ('verify_done', 'verify_piece_done'):
            continue
        key = row['run'], row['position'], row.get('result_seal')
        if row['event'] == 'verify_piece_done':
            pieces.setdefault(key, {})[row['unit']] = {
                k: v for k, v in row.items() if k not in ('event', 'run', 'time', 'ok')}
            continue
        group = pieces.pop(key, {})
        if group or 'receipts' in row:
            if not group or len(group) != row.get('units') or digest(group) != row.get('receipts'):
                continue
        own[row['run'], row['pid'], row['position']] = row
    return own


def _receipt(coord, facts, replay):
    """Sign only after accept compared this worker's successful replay to the staged bytes."""
    body = dict(facts, replay=replay, journal=local.prefix(coord.desk.folder/'events.jsonl'))
    return dict(body, mac=local.tag(coord.audit_key, b'replay', cache._encode(body)))


def _replayed_before(folder, facts, protocol_mod, own):
    """An ordinary seal or a self-consistent verify_done in a rewritten journal is insufficient."""
    try:
        secret = local.key()
        if not secret:
            return None
        path = folder/f'{facts["position"]:04}.json'
        body = _unseal(protocol_mod, json.loads(local.read(path, space.NOTE)))
        signature = body.pop('mac')
        if not hmac.compare_digest(signature, local.tag(secret, b'replay', cache._encode(body))):
            return None
        prefix = body.pop('journal')
        if prefix != local.prefix(folder.parent.parent/'events.jsonl', prefix['bytes']):
            return None
        note = body.pop('replay')
        if cache._encode(body) != cache._encode(facts):
            return None
        line = own.get((note['run'], note['pid'], facts['position'])) or {}
        expected = {k: v for k, v in line.items() if k not in ('event', 'time', 'ok')}
        same = cache._encode(expected) == cache._encode({k: v for k, v in note.items() if k != 'finished_at'})
        return note if same and line.get('result_seal') == facts['result_seal'] else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None


def _proven(coord, part, tar_path, body, tasks, seal):
    """({position: note} of replays that really hold, positions whose note does not). Writes nothing.

    The archive must be verified already. Its documents are read where they are, so that a pause can say what is
    proven without unpacking anything. A note is only a file name until everything it depends on was compared.
    """
    folder, proven, doubtful = _receipts(coord.desk, body['shard_id'], seal), {}, []
    noted = [t for item, t in zip(body['items'], tasks)
             if item['state'] == 'played' and os.path.lexists(folder/f'{t["ordinal"]:04}.json')]
    if not noted:
        return proven, doubtful
    verifier, own, unseal = _verifier(), _own_replays(coord.desk, part.source.digest), part.source.protocol.unseal
    sizes = {m['path']: dict(bytes=m['size'], sha256=m['sha256']) for m in body['tar']['members']}
    with tarfile.open(tar_path, 'r:') as tar:
        for t in noted:
            pos, prefix = t['ordinal'], _expected_item_prefix(t)+'/'
            files = {k.removeprefix(prefix): v for k, v in sizes.items() if k.startswith(prefix+'reference/')}

            # Import normalizes the schedule before replay. Use the installed bytes if present.
            schedule = f"reference/{t['split']}/{source.SCHEDULE}"
            if (part.home/schedule).is_file():
                files[schedule] = ledger.describe(part.home/schedule)

            def read(name, expected):
                with gzip.open(tar.extractfile(f'{prefix}{part.folder(pos)}/{name}')) as f:
                    return unseal(json.load(f), expected)
            try:
                branches, role, proof = _wanted_proof(part, t, read)
                note = _replayed_before(folder, _receipt_facts(
                    coord, t, files, branches, role, part.source.digest(proof), seal, verifier),
                    part.source.protocol, own)
            except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, zlib.error, MemoryError):
                note = None                         # whether the game is sound is for its replay to say
            if note is None:
                doubtful.append(pos)
            else:
                proven[pos] = note
    return proven, doubtful


def _sweep_dead_import(desk, tasks, record):
    """Remove what a killed import of this very shard left half written. The desk is locked, so nobody uses it."""
    names = [t['attempt'] for t in tasks]+[p['attempt'] for p in (record.get('pending_proof_attempts') or {}).values()]
    left = list((desk.folder/'helpers').glob(f'shard-import-{record["shard_id"]}-*'))
    for name in names:
        left.extend((desk.folder/'attempts').glob(f'.pending-{name}-*'))
    for folder in left:
        shutil.rmtree(folder, ignore_errors=True)


def _forget_receipts(desk, shard_id, seal=None):
    base = desk.folder/RECEIPTS_DIR
    for p in [_receipts(desk, shard_id, seal)] if seal else sorted(base.glob(f'{shard_id}-*')):
        shutil.rmtree(p, ignore_errors=True)
    try:
        base.rmdir()                                # only when empty
    except OSError:
        pass


PLACED = {GAME: 'published', FORKS: 'published_proofs', PARENT: 'published_parent_proofs'}


def _placed_now(desk):
    """What this call has put into the study, from its own lines in the journal."""
    out = {name: [] for name in PLACED.values()}
    for r in ledger.events(desk.folder)[0]:
        if r.get('event') == 'published' and r.get('run') == desk.run:
            out[PLACED[r['kind']]].append(r['position'])
    return out


def _placed_so_far(desk, record):
    """Also count this lease's installed attempts if the journal survived but no pause could be recorded."""
    now, earlier = _placed_now(desk), (record.get('paused') or {}).get('placed') or {}
    if record['state'] == 'staging':
        attempts = {t['attempt'] for t in record['task_body']['tasks']}
        attempts.update(p['attempt'] for p in (record.get('pending_proof_attempts') or {}).values())
        for row in ledger.events(desk.folder)[0]:
            if row['event'] == 'published' and row['attempt'] in attempts:
                placed = now[PLACED[row['kind']]]
                if row['position'] not in placed:
                    placed.append(row['position'])
        for placed in now.values():
            placed.sort()
    return {k: earlier.get(k, [])+[p for p in now[k] if p not in earlier.get(k, [])] for k in now}


def _pause_import(coord, protocol_mod, record, seal, why, *, replayed=(), doubtful=(), remaining=(), lost=(),
                  verified_replay=None, disk=None):
    """End this import without a verdict. The lease stays, so nobody else plays or publishes these games."""
    before = record.get('paused') or {}
    times = before.get('times', 0)+1 if before.get('result_seal') == seal else 1
    now = _placed_now(coord.desk)
    paused = dict(result_seal=seal, why=why, at=_iso(_utc_now()), times=times, replayed=sorted(replayed),
                  doubtful=sorted(doubtful), remaining=sorted(remaining), lost=list(lost), disk=disk,
                  placed=_placed_so_far(coord.desk, record))
    noted = True
    try:
        _save_record(coord.desk, protocol_mod, dict(record, paused=paused))
        coord.desk.add('shard_paused', shard_id=record['shard_id'], **paused)
    except OSError as e:
        if not guard.full(e):
            raise
        noted = False                               # not even this fits. The lease is still there, whichever it is
        record = _load_record_file(_record_path(coord.desk, record['shard_id']), protocol_mod)
    return dict(
        status='paused',
        duplicate=False,
        changed=any(now.values()),
        shard_id=record['shard_id'],
        lease=record['state'],
        noted=noted,
        task_seal=record['task_seal'],
        result_seal=seal,
        stopped=why,
        paused=paused,
        **now,
        waiting=[],
        closed_splits=[],
        verified_replay=verified_replay,
        limits=coord.limits.describe(),
        peak=coord.peak,
        resume='run the same shard-import again when the machine has room; the result pack stays valid',
    )


def import_shard(part, select, *, engine, profile, result_dir, seal, verify_replay=True,
                 limits=None, launch=None, say=None, branch_parallel=False):
    """Authoritative coordinator: mandatorily verify raw recordings by independent replay and merge in frozen order."""
    require(verify_replay is True,
            'authoritative independent replay verification is mandatory and cannot be disabled')
    _require_formal_part(part)
    coord = _make_coord(part, select, engine, profile, limits or coordinator.Limits(1), launch, say)
    try:
        _authoritative_prologue(coord, part)
    except guard.Paused as e:
        return dict(status='paused', stopped=e.why, changed=False, result_seal=seal)
    try:
        result = _import_one(coord, profile, Path(result_dir), seal, branch_parallel=branch_parallel)
        result['progress'] = part.progress()
        return result
    finally:
        coord.desk.close()


def _accepted_state(coord, results):
    """Final placement for accepted tasks only. An earlier pack may have landed during a later import."""
    part = coord.part
    ready, waiting, pending, failed = set(), set(), set(), set()
    for shard_id in {r['shard_id'] for r in results if r['status'] in ('imported', 'duplicate')}:
        record = _load_record_file(_record_path(coord.desk, shard_id), part.source.protocol)
        for pos_str, entry in record['accepted_files'].items():
            pos = int(pos_str)
            proof = entry.get('proof_file') or entry.get('fork_file')
            if not all((part.home/name).is_file() for name in entry['files']):
                waiting.add(pos)
            elif any(FAILED_RE.fullmatch(Path(rel).name) for rel in entry['files']):
                failed.add(pos)
            elif not proof or not (part.home/proof).is_file():
                pending.add(pos)
            else:
                require(ledger.describe(part.home/proof) == (entry.get('proof_desc') or entry.get('fork_desc')),
                        f'published proof changed at position {pos}')
                ready.add(pos)
    return dict(ready=sorted(ready), waiting=sorted(waiting), pending_proofs=sorted(pending), failed=sorted(failed))


def import_shards(part, select, *, engine, profile, packs, limits=None, launch=None, say=None, branch_parallel=False):
    """Independently verify {result, seal} pairs. Refusals are local, a resource pause stops the batch."""
    _require_formal_part(part)
    require(isinstance(packs, list) and packs and all(
        isinstance(p, dict) and set(p) == {'result', 'seal'} and _is_hex64(p['seal'])
        and isinstance(p['result'], (str, Path)) and str(p['result']) for p in packs),
        'expected a non-empty list of result directories with their SHA-256 seals')
    coord = _make_coord(part, select, engine, profile, limits or coordinator.Limits(1), launch, say)
    try:
        history = _authoritative_prologue(coord, part)
    except (guard.Paused, OSError) as e:
        if not (isinstance(e, guard.Paused) or guard.full(e)):
            raise
        return dict(status='paused', stopped=getattr(e, 'why', 'no-space'), packs=[],
                    unprocessed=list(range(len(packs))))
    try:
        live = _bindings(coord, profile)
        leases = open_positions(coord.desk, part.source.protocol, part.binding())
        run, _, pid = coord.desk.run.rpartition('-')
        results = []
        status = 'accepted'
        for index, spec in enumerate(packs):
            # One lock and one Evidence throughout. Journal queries, receipts and disk bills are per pack.
            coord.desk.run = f'{run}-{index}-{pid}'
            start = time.monotonic()
            if index:
                _boundary(coord)
            result = _import_one(coord, profile, Path(spec['result']), spec['seal'], leases=leases, live=live,
                                 branch_parallel=branch_parallel)
            if result['status'] != 'paused':
                _boundary(coord)
            result.update(index=index, seconds=round(time.monotonic()-start, 6))
            results.append(result)
            coord.say(dict(stage='shard-import', run=coord.desk.run, index=index, shard_id=result.get('shard_id'),
                           status=result['status'], seconds=result['seconds']))
            if result['status'] == 'paused':
                status = 'paused'
                break
            if result['status'] == 'refused':
                status = 'refused'
        return dict(status=status, history=history, packs=results, unprocessed=list(range(len(results), len(packs))),
                    **_accepted_state(coord, results))
    finally:
        coord.desk.close()


def _import_one(coord, profile, result_dir, seal, *, leases=None, live=None, branch_parallel=False):
    """Under the caller's lock. Drop all per-pack state before processing another result."""
    part = coord.part
    split_replay = bool(branch_parallel and coord.limits.workers >= 2)
    started = time.monotonic()
    committing = False
    checking_result = False
    tmp_dir = None
    before_sig = None
    judged = None               # (shard_id, seal, record) while an error is a verdict on this very pack
    pack = None                 # the same once a shortage pauses the import instead of failing it
    made = []                   # attempts of this call while it may still take them back
    outcome = dict(lost=[], verified_replay=None)
    try:
        protocol_mod, archive, digest = part.source.protocol, part.source.archive, part.source.digest
        live_reg, live_prof, live_prod = live or _bindings(coord, profile)

        # 1. Validate result pack directory and unseal result.json against user-supplied seal.
        checking_result = True
        _plain(result_dir, stat.S_ISDIR)
        result_dir = result_dir.resolve()
        dir_names = {p.name for p in result_dir.iterdir()}
        require(dir_names == {RESULT_INDEX, RESULT_TAR},
                f'result pack must contain only {RESULT_INDEX} and {RESULT_TAR}, found: {sorted(dir_names)}')
        result_body, actual_seal = _load_sealed(result_dir/RESULT_INDEX, protocol_mod, seal)
        _validate_result_body(result_body)
        require(actual_seal == seal, 'result seal mismatch')

        # 2. Look up authoritative shard record (never trust remote shard_id or task list).
        shard_id = result_body['shard_id']
        rec_path = _record_path(coord.desk, shard_id)
        require(rec_path.is_file(), f'unknown shard_id {shard_id}: not exported by this coordinator')
        record = _load_record_file(rec_path, protocol_mod)
        task_body = _check_authoritative_record_live(part, record, live_reg, live_prof, live_prod)
        by_prefix = {_expected_item_prefix(t): t for t in task_body['tasks']}

        # 3. Verify result metadata binds to authoritative shard record.
        res_prod, task_prod = result_body['producer'], task_body['producer']
        require(result_body['task_seal'] == record['task_seal']
                and result_body['study_folder'] == task_body['study_folder']
                and result_body['binding'] == task_body['binding']
                and result_body['registration'] == task_body['registration']
                and result_body['engine'] == task_body['engine']
                and result_body['profile'] == task_body['profile']
                and res_prod.get('role') == task_prod['role']
                and res_prod.get('proof_contract') == task_prod['proof_contract']
                and res_prod.get('code') == task_prod['code']
                and res_prod.get('loop') == task_prod['loop']
                and res_prod.get('siege') == task_prod['siege']
                and (task_prod['role'] != 'earlier' or res_prod.get('revision') == task_prod['revision']),
                'result pack metadata does not match authoritative shard record')

        # 4. Check lease state: revoked / idempotent duplicate / crash-recovery / open.
        if record['state'] == 'released':
            raise ValueError(f'shard {shard_id} was released/revoked and cannot be imported')
        if record['state'] == 'imported':
            # Verify archive integrity even on duplicate so damaged packs are never accepted as duplicates.
            _verify_tar(result_dir/RESULT_TAR, result_body['tar'], allowed_fn=_result_member_allowed(by_prefix))
            require(actual_seal == record['result_seal'],
                    f'shard {shard_id} was already imported with different content')
            _verify_duplicate_intact(coord, part, record)
            return dict(
                status='duplicate',
                duplicate=True,
                changed=False,
                shard_id=shard_id,
                task_seal=record['task_seal'],
                result_seal=actual_seal,
                published=[],
                published_proofs=[],
                published_parent_proofs=[],
                waiting=record.get('waiting', []),
                closed_splits=[],
                verified_replay=record.get('verified_replay'),
            )

        if leases is not None:
            require(all(leases.get(t['ordinal']) == shard_id for t in task_body['tasks']),
                    'result does not own every live lease')
        recovering_staging = record['state'] == 'staging'
        if recovering_staging:
            require(actual_seal == record['pending_result_seal'],
                    f'shard {shard_id} crashed while importing another result pack')
        else:
            require(record['state'] == 'open', f'unexpected shard state: {record["state"]}')

        # 5. PHASE 1: Complete zero-write verification of the ENTIRE result pack.
        require(result_body['complete'] is True, 'incomplete result pack refused')
        require(len(result_body['items']) == len(task_body['tasks']),
                'result pack items count does not match authoritative shard tasks')
        for item, t in zip(result_body['items'], task_body['tasks']):
            require(item['ordinal'] == t['ordinal'] and item['split'] == t['split']
                    and item['split_ordinal'] == t['split_ordinal']
                    and item['job'] == t['job'] and item['artifact'] == t['artifact']
                    and item['attempt'] == t['attempt']
                    and item['require_fork_replay'] == t['require_fork_replay'],
                    f'result pack item mismatch at position {t["ordinal"]}')

        # Verify no overlap against live study state or active attempts (except our own crash recovery).
        active_attempts = _active_attempt_positions(coord.desk)
        for t in task_body['tasks']:
            pos = t['ordinal']
            cur_state = part.state(pos)
            if cur_state == 'played':
                require(recovering_staging, f'position {pos} is already played; overlapping data refused')
            elif cur_state == 'failed' and not t['retry']:
                require(recovering_staging, f'position {pos} is already failed and shard is not a retry')
            if pos in active_attempts:
                require(recovering_staging and active_attempts[pos] == t['attempt'],
                        f'position {pos} already has an active/staged attempt {active_attempts[pos]}')

        # Too little for one replay or for all files of this import: a sound pack waits before anything is unpacked.
        receipts = _receipts(coord.desk, shard_id, actual_seal)
        judged = pack = (shard_id, actual_seal, record)
        allowed = _result_member_allowed(by_prefix)
        members = _tar_members(result_dir/RESULT_TAR, result_body['tar'], allowed_fn=allowed)
        played = [t['ordinal'] for item, t in zip(result_body['items'], task_body['tasks']) if item['state'] == 'played']
        proven = {}
        if receipts.is_dir():
            _verify_tar(result_dir/RESULT_TAR, result_body['tar'], allowed_fn=allowed)
            proven = _proven(coord, part, result_dir/RESULT_TAR, result_body, task_body['tasks'], actual_seal)[0]
        before_sig = {s: signal.signal(s, coord._signal) for s in (signal.SIGINT, signal.SIGTERM)}
        guard.idle_claims(coord.desk.folder/'claims', (t['job'] for t in task_body['tasks']), remote=False)
        _sweep_dead_import(coord.desk, task_body['tasks'], record)
        room = coord.space = space.plan(
            coord, part, task_body['tasks'], members, {p: t['ordinal'] for p, t in by_prefix.items()},
            record_bytes=rec_path.stat().st_size, replays=len(played)-len(proven))
        if split_replay:
            # Before extraction only the frozen menu budget is known. Reprice from actual plans below.
            settings = part.frozen['plan']['settings']
            probes = len(settings['probes']) + int(settings.get('screen_probe', False))
            space.reserve_pieces(room, (len(played)-len(proven)) * (1 + probes*settings['alternatives']))
            # PID samples go into both the final record and the journal.
            room.bill['measurements'] = room.costs.lines(2*space.ROW*(1+coord.limits.workers))
        why = room.short(replay=len(proven) < len(played))
        if why:
            raise guard.Paused(why)

        # Verify tar strictly BEFORE extracting, then extract into temp helper dir on same filesystem.
        tmp_dir = coord.desk.helper_dir(f'shard-import-{shard_id}')
        extracted = tmp_dir/'extracted'
        extracted.mkdir(parents=True)
        room.done('open')
        _verify_tar(result_dir/RESULT_TAR, result_body['tar'], allowed_fn=allowed, extract_to=extracted, room=room)
        room.done('unpack')

        # Phase 1a: Prepare isolated verification stages and perform structural/identity checks.
        prepared_items = []
        to_verify = []
        for item, t in zip(result_body['items'], task_body['tasks']):
            pos = t['ordinal']
            sp = t['split']
            job = part.jobs[pos - 1]
            prefix = _expected_item_prefix(t)
            item_dir = extracted/prefix
            require(item_dir.is_dir(), f'missing extracted item folder for position {pos}')

            found_rels = sorted(p.relative_to(item_dir).as_posix()
                                for p in item_dir.rglob('*') if p.is_symlink() or not p.is_dir())
            odd = [r for r in found_rels if (item_dir/r).is_symlink() or not (item_dir/r).is_file()]
            require(not odd, f'non-ordinary extracted files for position {pos}: {", ".join(odd)}')
            require(found_rels == sorted(item['files']),
                    f'result pack files list disagrees with archive members for position {pos}')

            game_rels = [r for r in found_rels if r.startswith('reference/')]
            proof_rels = [r for r in found_rels if r.startswith('pilot/')]
            require(set(game_rels) | set(proof_rels) == set(found_rels),
                    f'unexpected file category in position {pos}')

            # Build isolated authoritative verification stage with LIVE protocol & order.
            room.check()
            item_stage = tmp_dir/'stages'/t['attempt']/'study'
            part.prepare_stage(item_stage)
            room.paid('stage', room.stage_cost)
            room.done('stages')
            for rel in game_rels:
                dst = item_stage/rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.link(item_dir/rel, dst)
            raw_game_files = {rel: ledger.describe(item_stage/rel) for rel in sorted(game_rels)}

            # Full authoritative identity, exact file set, schedule, recording, evidence and Q-fork check!
            row = part.check_game(pos, item_stage, raw_game_files)
            require(row['state'] in ('played', 'failed'), f'unexpected checked state for position {pos}')
            require(row['state'] == item['state'],
                    f'remote claimed state {item["state"]} but raw recording is {row["state"]} at pos {pos}')

            # Never replace any existing file in part.home: compare every colliding target right now.
            for rel in sorted(game_rels):
                home_target = part.home/rel
                if home_target.exists():
                    coord._same(item_stage/rel, home_target)

            # Normalize schedule.json.gz to authoritative bytes AFTER verifying remote schedule matched digest.
            sched_rel = f'reference/{sp}/{source.SCHEDULE}'
            sched_home = part.home/sched_rel
            sched_stage = item_stage/sched_rel
            sched_stage.unlink()
            if sched_home.is_file():
                os.link(sched_home, sched_stage)
            else:
                room.check()
                archive.write(sched_stage, part.schedule(sp))
            room.paid('stage', room.schedule_cost[sp])
            game_files = {rel: ledger.describe(item_stage/rel) for rel in sorted(game_rels)}

            entry = dict(
                task=t,
                row=row,
                item_stage=item_stage,
                game_files=game_files,
                replay_branches=False,
                proof_role=None,
                wanted_proof=None,
                wanted_proof_digest=None,
                remote_proof_path=None,
                proof_stage=None,
                proof_attempt_name=None,
                proof_rel=None,
                proof_files=None,
            )

            fork_rel = part.proof_path(pos, FORKS).as_posix()
            if row['state'] == 'played':
                if t['require_fork_replay']:
                    require(proof_rels == [fork_rel],
                            f'missing or unexpected fork proof for position {pos}: {proof_rels}')
                    entry['remote_proof_path'] = item_dir/fork_rel
                else:
                    require(not proof_rels,
                            f'unexpected proof files in result pack for position {pos}: {proof_rels}')
                gfolder = item_stage/part.folder(pos)
                replay_branches, proof_role, wanted_proof = _wanted_proof(
                    part, t, lambda name, expected, gfolder=gfolder: archive.read(gfolder/name, expected))
                if t['require_fork_replay']:
                    remote_proof = archive.read(entry['remote_proof_path'])
                    diff = proof_differs(part.source, remote_proof, wanted_proof, whole=True)
                    require(not diff,
                            f'remote fork proof disagrees with authoritative proof at pos {pos}: {", ".join(diff)}')
                entry.update(
                    replay_branches=replay_branches,
                    proof_role=proof_role,
                    wanted_proof=wanted_proof,
                    wanted_proof_digest=digest(wanted_proof),
                )
                to_verify.append(entry)
            else:
                require(not proof_rels,
                        f'unexpected proof files in result pack for position {pos}: {proof_rels}')
            prepared_items.append(entry)
        room.done('stage')
        room.bill['proof'] = sum((room.costs.proof(space.packed(e['wanted_proof'])) for e in to_verify), room.costs.none)

        # Phase 1b: MANDATORY independent authoritative replay of EVERY played game (parent + all Q forks).
        # Never trusts remote seal, summary, labels, Q forks, payments, or remote proof files.
        # Always in processes of its own, so that the limits of this machine hold for one replay as for many.
        checking_result = False
        judged = None                               # from here on only a finished replay is a verdict
        t_verify = time.monotonic()
        verifier, own = _verifier(), _own_replays(coord.desk, part.source.digest)
        wanted = {e['task']['ordinal']: (e, _receipt_facts(
            coord, e['task'], e['game_files'], e['replay_branches'], e['proof_role'], e['wanted_proof_digest'],
            actual_seal, verifier)) for e in to_verify}
        replayed = {pos: note for pos, (_, facts) in wanted.items()
                    if (note := _replayed_before(receipts, facts, protocol_mod, own)) is not None}
        reused = sorted(replayed)
        tasks = [
            dict(coord.task, kind=worker.SHARD_VERIFY, positions=[pos], shard_id=shard_id,
                 claim=str(coord.desk.claim(worker.SHARD_VERIFY, e['task']['job'])),
                 items=[dict(
                     position=pos,
                     item_stage=str(e['item_stage']),
                     game_files=e['game_files'],
                     require_fork_replay=e['task']['require_fork_replay'],
                     remote_proof_path=str(e['remote_proof_path']) if e['remote_proof_path'] else None,
                 )])
            for pos, (e, _) in wanted.items() if pos not in replayed
        ]

        activity = shard_branch.Activity()
        groups = {}
        if split_replay:
            judged = pack
            queue = []
            for task in tasks:
                pos = task['positions'][0]
                entry = wanted[pos][0]
                view = shard_branch.staged(part, entry['item_stage'])
                plan = branching.plan_replay_branches(view, pos) if entry['replay_branches'] else None
                if plan:
                    groups[pos] = shard_branch.SplitReplay(view, pos, plan)
                    queue.extend(groups[pos].tasks(task, coord.desk))
                else:
                    queue.append(task)  # no recorded forks: keep the full original verifier
            tasks = queue
            space.reserve_pieces(room, sum(len(g.pieces) for g in groups.values()))
            judged = None

        def accept(payload, h_item, row):
            nonlocal judged
            pos = h_item['position']
            entry, facts = wanted[pos]
            judged = (shard_id, actual_seal, record)
            if h_item.get('ok') is not True:
                raise ValueError(f'authoritative replay failed at pos {pos}: '
                                 f'{h_item.get("error", "missing verification result")}')
            if pos in groups:
                group = groups[pos]
                proof = group.accept(payload, h_item, row)
                if proof is None:
                    judged = None
                    return
                require(not proof_differs(part.source, proof, entry['wanted_proof']),
                        'assembled authoritative proof disagrees with recording')
                if entry['remote_proof_path']:
                    remote = archive.read(entry['remote_proof_path'])
                    require(not proof_differs(part.source, remote, proof), 'remote proof changed during replay')
                reports = list(group.received.values())
                row = dict(shard_id=shard_id, result_seal=actual_seal, position=pos, pid=row['pid'], exit=0,
                           units=len(reports), receipts=digest(group.received),
                           peak=max(r['peak'] for r in reports), threads=max(r['threads'] for r in reports),
                           processor_seconds=round(sum(r['processor_seconds'] for r in reports), 3),
                           seconds=round(sum(r['seconds'] for r in reports), 3))
                h_item = dict(files=entry['game_files'], state='played', replay_branches=True,
                              proof_role=FORKS, proof_digest=digest(proof))
            cur_files = {rel: ledger.describe(entry['item_stage']/rel) for rel in sorted(entry['game_files'])}
            require(cur_files == entry['game_files'] == h_item.get('files'),
                    f'staged files changed during authoritative verification at pos {pos}')
            require(h_item.get('state') == 'played'
                    and h_item.get('replay_branches') == entry['replay_branches']
                    and h_item.get('proof_role') == entry['proof_role']
                    and h_item.get('proof_digest') == entry['wanted_proof_digest'],
                    f'shard-verify helper result disagrees with coordinator at pos {pos}')
            if pos in groups:
                coord.desk.add('verify_done', ok=True, **row)
                coord.say(dict(stage='verify-done', ok=True, **row))
            judged = None
            replayed[pos] = dict(row, finished_at=_iso(_utc_now()), run=coord.desk.run)
            if coord.audit_key:
                note = _sealed(protocol_mod, _receipt(coord, facts, replayed[pos]))
                # Costs.receipt budgets one NOTE. A very long source path can make
                # the optional recovery record too large, in which case replay again.
                if len(json.dumps(note, sort_keys=True, indent=1, allow_nan=False).encode()) <= space.NOTE:
                    receipts.mkdir(parents=True, exist_ok=True)
                    ledger.dump(receipts/f'{pos:04}.json', note)

        def room_for_replay():
            if coord._helpers or len(replayed) > len(reused):
                room.done('locks')
            room.bill['replay'] = space.replaying(room, len(wanted)-len(replayed), len(coord._helpers))
            return room.short()

        lost, most = coord._run_replays(worker.SHARD_VERIFY, tasks, accept, room=room_for_replay,
                                        activity=activity, shard_id=shard_id, result_seal=actual_seal)
        remaining = sorted(set(wanted)-set(replayed))
        verified_replay = dict(
            mandatory=True,
            parent_only=sorted(p for p in replayed if not wanted[p][0]['replay_branches']),
            with_forks=sorted(p for p in replayed if wanted[p][0]['replay_branches']),
            failed_records=sorted(e['task']['ordinal'] for e in prepared_items if e['row']['state'] == 'failed'),
            requested_workers=coord.limits.workers,
            observed_workers=most,
            degraded=most < min(coord.limits.workers, len(tasks)),
            degradation_reasons=sorted(coord.degradation_reasons),
            reused=reused,
            replays=[replayed[p] for p in sorted(replayed)],
            seconds=round(time.monotonic() - t_verify, 3),
            processor_seconds=round(sum(activity.cpu.values()), 3),
            branch_parallel=split_replay,
            activity=activity.report(),
            peak={k: coord.peak[k] for k in ('one', 'together', 'coordinator', 'total_rss', 'threads',
                                             'memory_left', 'disk_left')},
        )
        outcome.update(lost=lost, verified_replay=verified_replay)
        if remaining:
            require(coord.halt, f'positions {remaining} were not replayed')
            raise guard.Paused(coord.halt)
        room.done('replay', 'locks', 'pieces')
        if split_replay:
            room.bill['measurements'] = room.costs.lines(2*len(json.dumps(verified_replay['activity'], indent=1)))

        # Stage authoritative proof files (written ONLY by the coordinator after replay passed!).
        replay_done = time.monotonic()
        pending_proofs_prev = record.get('pending_proof_attempts') or {}
        pending_forks_prev = record.get('pending_fork_attempts') or {}
        for entry in prepared_items:
            if entry['proof_role'] is None:
                continue
            t = entry['task']
            pos = t['ordinal']
            job_key = t['job']
            role = entry['proof_role']
            proof_rel = part.proof_path(pos, role).as_posix()
            prev = pending_proofs_prev.get(str(pos)) if recovering_staging else None
            if isinstance(prev, dict) and prev.get('role') == role and prev.get('attempt'):
                proof_attempt_name = prev['attempt']
            elif recovering_staging and role == FORKS and pending_forks_prev.get(str(pos)):
                proof_attempt_name = pending_forks_prev[str(pos)]
            else:
                proof_attempt_name = _next_proof_attempt_name(coord.desk, role, pos, job_key)
            proof_stage = tmp_dir/'proof_stages'/proof_attempt_name/'study'
            room.check()
            archive.write(proof_stage/proof_rel, entry['wanted_proof'])
            if (part.home/proof_rel).exists():
                coord._same(proof_stage/proof_rel, part.home/proof_rel)
            entry.update(
                proof_stage=proof_stage,
                proof_attempt_name=proof_attempt_name,
                proof_rel=proof_rel,
                proof_files={proof_rel: ledger.describe(proof_stage/proof_rel)},
            )
            room.paid('proof', room.costs.proof(space.packed(entry['wanted_proof'])))
            room.done('proofs')
        room.done('proof', 'proofs')

        # Final re-check of room, authoritative claim & existing files right before ANY commit!
        room.check()
        coord._alone()
        part.claim()
        _boundary(coord)

        # 6. PHASE 2: Atomic staging commit + per-split ordered publication + partition closure.
        pending_proof_attempts = {
            str(vi['task']['ordinal']): dict(role=vi['proof_role'], attempt=vi['proof_attempt_name'])
            for vi in prepared_items if vi['proof_attempt_name'] is not None
        }
        pending_fork_attempts = {
            str(vi['task']['ordinal']): vi['proof_attempt_name']
            for vi in prepared_items if vi['proof_attempt_name'] is not None and vi['proof_role'] == FORKS
        }
        staging_record = dict(record, state='staging', pending_result_seal=actual_seal,
                              pending_proof_attempts=pending_proof_attempts,
                              pending_fork_attempts=pending_fork_attempts)
        committing = True
        _save_record(coord.desk, protocol_mod, staging_record)
        room.paid('commit', room.record_cost)

        prior_events = ledger.events(coord.desk.folder)[0]
        prior_seen = {r['attempt'] for r in prior_events if r['event'] in ('staged', 'published', 'superseded')}

        newly_verified_rows = {}
        newly_retry_positions = []
        accepted_files = {}
        staged_rows = []            # said only when all attempts are there, because until then they can be taken back

        def materialize(name, task, stage_src, rel_files):
            room.check()
            known = (coord.desk.folder/'attempts'/name).exists()
            attempt = _materialize_attempt(coord.desk, name, task, stage_src, rel_files, allow_existing=recovering_staging)
            if not known:
                made.append(attempt.folder)
            room.paid('commit', room.costs.attempt(rel_files))
            room.done('attempts')
            return attempt

        for vi in prepared_items:
            t = vi['task']
            pos = t['ordinal']
            job_key = t['job']
            game_task = dict(
                kind=GAME,
                position=pos,
                job=job_key,
                binding=part.binding(),
                shard_id=shard_id,
                source='shard-import',
                claim=str(coord.desk.claim(GAME, job_key)),
            )
            ga = materialize(t['attempt'], game_task, vi['item_stage'], vi['game_files'])
            if ga.folder.name not in prior_seen:
                staged_rows.append(dict(kind=GAME, position=pos, attempt=ga.folder.name,
                                        files=ga.files, shard_id=shard_id,
                                        **{k: vi['row'][k] for k in ('state', 'status', 'ending') if k in vi['row']}))
            newly_verified_rows[pos] = vi['row']
            if t['retry']:
                newly_retry_positions.append(pos)

            acc_entry = dict(attempt=ga.folder.name, files=vi['game_files'],
                             proof_role=None, proof_attempt=None, proof_file=None, proof_desc=None,
                             fork_attempt=None, fork_file=None, fork_desc=None)
            if vi['proof_stage'] is not None:
                p_role = vi['proof_role']
                proof_task = dict(
                    kind=p_role,
                    position=pos,
                    job=job_key,
                    binding=part.binding(),
                    shard_id=shard_id,
                    source='shard-import',
                    claim=str(coord.desk.claim(p_role, job_key)),
                )
                pa = materialize(vi['proof_attempt_name'], proof_task, vi['proof_stage'], vi['proof_files'])
                if pa.folder.name not in prior_seen:
                    staged_rows.append(dict(kind=p_role, position=pos, attempt=pa.folder.name,
                                            files=pa.files, shard_id=shard_id))
                p_desc = vi['proof_files'][vi['proof_rel']]
                acc_entry.update(proof_role=p_role, proof_attempt=pa.folder.name,
                                 proof_file=vi['proof_rel'], proof_desc=p_desc)
                if p_role == FORKS:
                    acc_entry.update(fork_attempt=pa.folder.name, fork_file=vi['proof_rel'], fork_desc=p_desc)
            accepted_files[str(pos)] = acc_entry

        # The last moment at which this import can still leave nothing behind. From here on it can only be finished.
        room.check()
        _sync_dir(coord.desk.folder/'attempts')
        _sync_dir(coord.desk.folder)
        made.clear()
        pack = (shard_id, actual_seal, staging_record)
        for row in staged_rows:
            coord.desk.add('staged', **row)
        touched_splits = {t['split'] for t in task_body['tasks']}
        published_games, published_proofs, published_parent_proofs, waiting_games, closed_splits = _drain_ordered_publication(
            coord, part, touched_splits, shard_id=shard_id,
            newly_verified_rows=newly_verified_rows,
            newly_retry_positions=newly_retry_positions,
            room=room,
        )
        placed = _placed_so_far(coord.desk, record)

        final_record = dict(
            staging_record,
            state='imported',
            pending_result_seal=None,
            pending_proof_attempts=None,
            pending_fork_attempts=None,
            result_seal=actual_seal,
            imported_at=_iso(_utc_now()),
            **placed,
            waiting=waiting_games,
            verified_replay=verified_replay,
            accepted_files=accepted_files,
            paused=None,
        )
        _save_record(coord.desk, protocol_mod, final_record)
        _forget_receipts(coord.desk, shard_id)
        coord.desk.add('shard_imported', shard_id=shard_id, task_seal=record['task_seal'],
                       result_seal=actual_seal, published=published_games,
                       published_proofs=published_proofs, published_parent_proofs=published_parent_proofs,
                       waiting=waiting_games, closed_splits=closed_splits,
                       verified_replay=verified_replay)
        return dict(
            status='imported',
            duplicate=False,
            changed=True,
            shard_id=shard_id,
            task_seal=record['task_seal'],
            result_seal=actual_seal,
            published=published_games,
            published_proofs=published_proofs,
            published_parent_proofs=published_parent_proofs,
            waiting=waiting_games,
            closed_splits=closed_splits,
            verified_replay=verified_replay,
            **(dict(prepare_seconds=round(t_verify-started, 6),
                    publish_seconds=round(time.monotonic()-replay_done, 6)) if leases is not None else {}),
        )
    except BaseException as e:
        failure = None
        why = e.why if isinstance(e, guard.Paused) else 'no-space' if guard.full(e) else None
        if why is not None and pack is not None:
            # A directory flush or journal append may fail *after* the atomic final record replacement.
            # Never downgrade that lease. The same pack must pass the full duplicate check on restart.
            if committing and _load_record_file(rec_path, protocol_mod)['state'] == 'imported':
                return dict(status='paused', stopped=why, lease='imported', shard_id=shard_id,
                            task_seal=record['task_seal'], result_seal=actual_seal,
                            duplicate=False, changed=True, noted=False, verified_replay=verified_replay,
                            **_placed_now(coord.desk), waiting=waiting_games, closed_splits=closed_splits)
            disk = coord.space and coord.space.describe()
            # Only what this call made, and first of all: the notes below may need the room.
            for folder in ([tmp_dir] if tmp_dir else [])+made:
                shutil.rmtree(folder, ignore_errors=True)
            try:
                judged = pack
                _verify_tar(result_dir/RESULT_TAR, result_body['tar'], allowed_fn=allowed)
                judged = None
                proven, doubtful = _proven(
                    coord, part, result_dir/RESULT_TAR, result_body, task_body['tasks'], actual_seal)
                return _pause_import(coord, protocol_mod, pack[2], actual_seal, why, replayed=proven, doubtful=doubtful,
                                     remaining=[p for p in played if p not in proven], disk=disk, **outcome)
            except Exception as worse:              # above all a damaged archive, and that is no pause
                e = failure = worse
        if isinstance(e, Exception) and coord.desk.log is not None and not coord.desk.log.closed:
            if judged is not None and not isinstance(e, (OSError, MemoryError)):
                # A refused pack leaves no trace of its sound games either. The lease is as it was before.
                _forget_receipts(coord.desk, *judged[:2])
                if (judged[2].get('paused') or {}).get('result_seal') == judged[1]:
                    _save_record(coord.desk, part.source.protocol, dict(judged[2], paused=None))
            try:
                coord.desk.add('shard_refused', reason=str(e)[:512], result=str(result_dir))
            except Exception:
                pass
        if failure is not None:
            raise failure
        local_refusal = (checking_result or judged is not None) and not coord.halt and not coord.signals
        if leases is not None and local_refusal and isinstance(e, (
                ValueError, KeyError, TypeError, FileNotFoundError, EOFError, gzip.BadGzipFile, zlib.error)):
            return dict(status='refused', result_seal=seal, reason=str(e)[:512])
        raise
    finally:
        if before_sig is not None:
            for s, old in before_sig.items():
                signal.signal(s, old)
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        coord.space = None


# --- 4. AUTHORITATIVE RELEASE (DISCONNECT / TIMEOUT RECOVERY) ---

def release_shard(part, select, *, engine, profile, shard_id=None, expired=False, reason=None,
                  limits=None, launch=None, say=None):
    """Authoritative coordinator: revoke an unreturned/expired shard lease so its positions can be re-assigned."""
    _require_formal_part(part)
    require(bool(shard_id) ^ bool(expired), 'pass either --shard SHARD_ID or --expired')
    coord = _make_coord(part, select, engine, profile, limits, launch, say)
    _authoritative_prologue(coord, part)
    try:
        protocol_mod = part.source.protocol
        now = _utc_now()
        targets, kept = [], []
        if shard_id:
            rec_path = _record_path(coord.desk, shard_id)
            require(rec_path.is_file(), f'unknown shard_id: {shard_id}')
            rec = _load_record_file(rec_path, protocol_mod)
            require(rec['state'] != 'imported', f'shard {shard_id} is already imported and cannot be released')
            require(rec['state'] != 'staging', f'shard {shard_id} is mid-import; re-run shard-import to finish it')
            targets = [rec]
        else:
            for rec in _load_records(coord.desk, protocol_mod):
                if rec['state'] != 'open' or rec.get('expires_at') is None:
                    continue
                if _parse_iso(rec['expires_at']) <= now:
                    # Its games are back already and only wait for this machine. Nobody shall play them again.
                    (kept if rec.get('paused') else targets).append(rec)

        released = []
        freed_positions = []
        why = reason or ('expired' if expired else 'manual-release')
        for rec in targets:
            if rec['state'] == 'released':
                continue
            updated = dict(rec, state='released', released_at=_iso(now), release_reason=why, paused=None)
            _save_record(coord.desk, protocol_mod, updated)
            _forget_receipts(coord.desk, rec['shard_id'])
            pos_list = [t['ordinal'] for t in rec['task_body']['tasks']]
            released.append(rec['shard_id'])
            freed_positions.extend(pos_list)
            coord.desk.add('shard_released', shard_id=rec['shard_id'],
                           positions=pos_list, reason=why)
        return dict(
            status='released',
            released=released,
            freed_positions=sorted(freed_positions),
            kept_paused=[rec['shard_id'] for rec in kept],
            reason=why,
        )
    finally:
        coord.desk.close()


# --- 5. READ-ONLY SHARD STATUS ---

def summary(part):
    """Read-only summary of authoritative shards for this study (needs no engine)."""
    desk = ledger.Desk(part.base, part.home)
    records = _load_records(desk, part.source.protocol)
    proofs = waiting_proofs(desk, part)
    now = _utc_now()
    items = []
    leased = []
    counts = Counter()
    for rec in records:
        body = rec['task_body']
        st = rec['state']
        counts[st] += 1
        overdue = (st == 'open' and rec.get('expires_at') is not None
                   and _parse_iso(rec['expires_at']) <= now)
        pos_list = [t['ordinal'] for t in body['tasks']]
        if st in ('open', 'staging'):
            leased.extend(pos_list)
        live_waiting = [p for p in rec.get('waiting', []) if part.state(p) is None] if st == 'imported' else []
        items.append(dict(
            shard_id=rec['shard_id'],
            state=st,
            batch_id=rec.get('batch_id'),
            batch_index=rec.get('batch_index'),
            export_pending=rec.get('export_pending', False),
            overdue=overdue,
            created_at=rec['created_at'],
            expires_at=rec.get('expires_at'),
            imported_at=rec.get('imported_at'),
            released_at=rec.get('released_at'),
            release_reason=rec.get('release_reason'),
            producer_role=body['producer'].get('role'),
            proof_contract=body['producer'].get('proof_contract'),
            registration_gate=body['registration'].get('gate'),
            task_seal=rec['task_seal'],
            result_seal=rec.get('result_seal'),
            positions=pos_list,
            splits=dict(Counter(t['split'] for t in body['tasks'])),
            require_fork_replay=[t['ordinal'] for t in body['tasks'] if t['require_fork_replay']],
            published=rec.get('published', []),
            published_proofs=rec.get('published_proofs', []),
            published_parent_proofs=rec.get('published_parent_proofs', []),
            waiting=live_waiting,
            pending_proofs=[dict(position=p, kind=role) for p in pos_list if st == 'imported'
                            for role in sorted(proofs.get(p, ()))],
            paused=rec.get('paused'),
            verified_replay=rec.get('verified_replay'),
        ))
    return dict(
        counts=dict(counts),
        leased_positions=sorted(leased),
        shards=items,
    )


def shard_status(part):
    """Read-only report of all shards and study progress (needs no engine)."""
    desk = ledger.Desk(part.base, part.home)
    info = summary(part)
    return dict(
        status='read-only',
        home=str(part.home),
        staging=str(desk.folder),
        **part.binding(),
        coordinator_running=guard.held(desk.folder/'coordinator.lock'),
        progress=part.progress(),
        **info,
    )

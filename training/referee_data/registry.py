"""The persistent study root: which frozen selection may open which sealed games, once.

It lives apart from every result folder, so copying or renaming results changes nothing here.
Nothing is ever replaced. A sealed package names its registry, and a registry remembers its own
location, so an empty new one or a copy of it elsewhere opens nothing.

Real sealed games pass two decisions of a person. A permit, written by the sealed host, allows their
recording. A receipt, written here, spends the finished recordings. A real receipt is only issued to the
selection that holds the permit, and only for what the permitted host really finished.

This is bookkeeping for honest hosts. Someone who copies a whole machine, rewrites registry files
or invents a sealed package can still cheat. No local file can prevent that.
"""
from __future__ import annotations

import os
from pathlib import Path
from secrets import token_hex
from tempfile import NamedTemporaryFile

from training.loop.protocol import digest, encode, fingerprint, load, require, sealed
from training.loop.sim_evidence import Refused, need

SCHEMA = 'aoe2.referee.registry.v1'
RECEIPT, UNPERMITTED = 'aoe2.referee.holdout.v4', 'aoe2.referee.holdout.v3'
RECEIPT_KEYS = frozenset(('schema', 'registry', 'study', 'selection', 'selected', 'package', 'synthetic', 'salt',
                          'games', 'proof', 'tasks', 'permit'))
PERMIT = 'aoe2.referee.sealed-permit.v1'
PERMIT_KEYS = frozenset((
    'schema', 'registry', 'synthetic', 'study', 'selection', 'selected', 'package', 'proof', 'salt', 'schedule',
    'version', 'engine', 'pool', 'settings', 'tasks', 'host', 'root', 'approval'))
SELECTED = ('study', 'selection', 'selected', 'package', 'proof', 'salt', 'synthetic')   # equal in permit and receipt
PROOF = frozenset(('study', 'collection', 'schedule'))
HEAD = 'registry.json'


class Older(ValueError):
    """A receipt from before sealed games were bound to a frozen schedule or to a permit. It is never upgraded."""


def publish(path, body):
    """Write once. False if other content is already there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = sealed(body)
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, prefix='.partial-', delete=False) as tmp:
            pending = Path(tmp.name)
            tmp.write(encode(record)+b'\n')
            tmp.flush()
            os.fsync(tmp.fileno())
        try:
            os.link(pending, path)
        except FileExistsError:
            pass
        finally:
            pending.unlink(missing_ok=True)
    return load(path) == body


def games(m):
    """What a sealed manifest holds, as the host can also declare it before the export."""
    return sorted([r['family'], r['recording']] for r in m['matches'])


def create(root):
    """Set up a new empty study root. An existing folder is never adopted."""
    root = Path(root).resolve()
    root.mkdir(parents=True)
    require(publish(root/HEAD, dict(schema=SCHEMA, id=token_hex(32), root=str(root))), 'registry already exists')
    return Registry(root)


class Registry:
    def __init__(self, root):
        self.root = Path(root).resolve()
        require((self.root/HEAD).is_file(), 'no study registry here, create one first')
        head = load(self.root/HEAD)
        require(set(head) == {'schema', 'id', 'root'} and head['schema'] == SCHEMA and fingerprint(head['id']),
                'unknown study registry')
        require(head['root'] == str(self.root), 'this study registry was copied or moved')
        self.id = head['id']

    def _claim_path(self, kind, value):
        return self.root/'claims'/f'{digest([kind, value])}.json'

    def _claim(self, claims, holder):
        """Give every (kind, value) to one holder, or change nothing if another one has any of them."""
        claims = sorted(claims, key=digest)
        for kind, value in claims:
            path = self._claim_path(kind, value)
            require(not path.exists() or load(path)['holder'] == holder,
                    f'sealed games already spent on another selection: {kind}')
        for kind, value in claims:
            # Two hosts racing for the same games meet at the first one in this fixed order.
            require(publish(self._claim_path(kind, value), dict(kind=kind, value=value, holder=holder)),
                    f'sealed games already spent on another selection: {kind}')

    def permit_path(self, holder):
        return self.root/'sealed-permits'/f'{holder}.json'

    def held(self, holder, claims):
        """Whether this holder has every one of these (kind, value)."""
        paths = [self._claim_path(kind, value) for kind, value in claims]
        return all(p.is_file() and load(p)['holder'] == holder for p in paths)

    def permit(self, schedule):
        """(digest, body) of the recording permit that holds this frozen schedule. Reads the registry only."""
        try:
            path = self._claim_path('sealed-schedule', schedule)
            need(path.is_file(), 'no_recording_permit', 'BLOCKED')
            holder = load(path)['holder']
            need(fingerprint(holder) and self.permit_path(holder).is_file(), 'no_recording_permit', 'BLOCKED')
            body = load(self.permit_path(holder))
            need(type(body) is dict and body.get('schema') == PERMIT and set(body) == PERMIT_KEYS,
                 'older_or_unknown_permit', 'BLOCKED')
            need(digest(body) == holder and (body['registry'], body['schedule']) == (self.id, schedule)
                 and self.held(holder, [('sealed-schedule', schedule), ('sealed-host', body['host'])]),
                 'damaged_permit', 'BLOCKED')
        except Refused:
            raise
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise Refused('damaged_permit', 'BLOCKED') from exc
        return holder, body

    def _permitted(self, receipt):
        """The permit behind a real receipt. It was given to this very selection, for these tasks and openings."""
        holder, body = self.permit(receipt['proof']['schedule'])
        need(receipt['permit'] == holder and all(digest(receipt[k]) == digest(body[k]) for k in SELECTED),
             'permit_of_another_selection', 'MISMATCH')
        need(sorted(t for _, t in receipt['tasks']) == body['tasks']
             and self.held(holder, {('sealed-opening', f) for f, _ in receipt['games']}), 'permit_of_other_games', 'MISMATCH')
        return body

    def _receipt_path(self, receipt):
        return self.root/'receipts'/f'{digest(receipt)}.json'

    def receipt(self, **fields):
        """Real games need the proof of the fitted collection, one planned task per recording and the permit."""
        body = dict(dict(proof=None, tasks=None, permit=None), **fields, schema=RECEIPT, registry=self.id)
        require(set(body) == RECEIPT_KEYS and all(fingerprint(body[k]) for k in ('study', 'selection', 'package'))
                and isinstance(body['selected'], str) and body['selected'] and type(body['synthetic']) is bool
                and isinstance(body['salt'], str) and body['games'] and body['games'] == sorted(body['games'])
                and len({r for _, r in body['games']}) == len(body['games']), 'incomplete holdout request')
        proof, each = body['proof'], body['tasks']
        require((proof is None and each is None) if body['synthetic'] else (
            isinstance(proof, dict) and set(proof) == PROOF and all(map(fingerprint, proof.values())) and each
            and [r for r, _ in each] == sorted(r for _, r in body['games'])
            and len({t for _, t in each}) == len(each) and all(fingerprint(t) for _, t in each)),
            'holdout request without its frozen schedule')
        require(body['permit'] is None if body['synthetic'] else fingerprint(body['permit']),
                'holdout request without its recording permit')
        return body

    def authorize(self, *, plan=None, **fields):
        """Bind the named sealed games to one frozen selection, for good. A refusal writes nothing.

        plan is the frozen schedule of real games. Their permitted host checks its own finished recordings
        against it once more, and the receipt must name exactly those. No result is read here.
        """
        receipt = self.receipt(**fields)
        if receipt['synthetic']:
            need(not any(self._claim_path('sealed-opening', f).exists() for f, _ in receipt['games']),
                 'opening_reserved_by_a_recording_permit', 'BLOCKED')
        else:
            from . import sealed_host
            body = self._permitted(receipt)
            finished = sealed_host.finished(receipt['permit'], body, plan)
            need(receipt['tasks'] == sorted([sha, t] for t, (_, sha) in finished.items())
                 and receipt['games'] == sorted(map(list, finished.values())), 'not_the_recordings_of_the_host', 'MISMATCH')
        claims = {('recording', r) for _, r in receipt['games']}
        claims |= {('family', receipt['salt']+'\0'+f) for f, _ in receipt['games']}
        self._claim(claims, digest(receipt))
        require(publish(self._receipt_path(receipt), receipt), 'damaged receipt')
        return receipt

    def confirm(self, receipt):
        """The receipt was really issued here and still holds its games."""
        path = self._receipt_path(receipt)
        require(path.is_file() and load(path) == receipt, 'no holdout authorization for this selection')
        for _, recording in receipt['games']:
            claim = self._claim_path('recording', recording)
            require(claim.is_file() and load(claim)['holder'] == digest(receipt), 'damaged registry')
        if not receipt['synthetic']:
            self._permitted(receipt)

    def issued(self, declared):
        """The receipt that holds the first of these games, or None."""
        path = self._claim_path('recording', declared[0][1])
        if not path.is_file():
            return None
        receipt = load(self.root/'receipts'/f'{load(path)["holder"]}.json')
        if receipt['schema'] != RECEIPT:
            raise Older('older_receipt_without_recording_permit' if receipt['schema'] == UNPERMITTED
                        else 'older_receipt_without_frozen_schedule')
        self.confirm(receipt)
        return receipt

    def covers(self, salt, declared, tasks, schedule):
        """Whether real sealed recordings may be exported: exactly the games and tasks of one issued receipt."""
        receipt = self.issued(declared)
        return (receipt is not None and not receipt['synthetic'] and receipt['games'] == declared
                and receipt['salt'] == salt and tasks is not None and receipt['tasks'] == tasks
                and receipt['proof']['schedule'] == schedule)

    def open(self, m, receipt):
        """Allow one sealed package to be read. Called with its manifest, before any row is touched."""
        self.confirm(receipt)
        require(m['seal'] == self.id, 'sealed package belongs to another study registry')
        require(receipt['games'] == games(m) and receipt['salt'] == m['split_salt']
                and receipt['synthetic'] == (m['purpose'] == 'fixture'), 'receipt names other sealed games')
        holder = digest(receipt)
        # A second export of the same games is another package, and a renamed game keeps its world.
        self._claim({('receipt', holder)}, m['package'])
        self._claim({(k, r[k]) for r in m['matches'] for k in ('session', 'world', 'opening')}, holder)

    def result(self, receipt):
        """The published outcome of this receipt, or None."""
        self.confirm(receipt)
        path = self.root/'results'/f'{digest(receipt)}.json'
        return load(path) if path.is_file() else None

    def settle(self, receipt, report):
        self.confirm(receipt)
        require(publish(self.root/'results'/f'{digest(receipt)}.json', report), 'another result is already recorded')
        return self.result(receipt)

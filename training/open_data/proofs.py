"""Who recorded a study, and whether a replay proof is one of exactly this game in exactly this role.

A proof is a small file beside the recording. It is believed only if every field equals what the
archive itself says. Whoever reads it builds the whole expected proof from the recorded summary and
evidence and compares the two, so a parent proof filed as a fork proof, the proof of another game,
a missing field and an additional one are all refused. A game without any fork has a fork proof too:
it says that all of its zero forks were played again.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import zlib

from training.loop import archive, pool, siege
from training.loop.protocol import digest, require, unseal

SCHEMA = 'ab.loop.replay-proof.v2'
PARENT, FORKS = 'parent', 'forks'
FOLDERS = {PARENT: 'replayed', FORKS: 'replayed-forks'}
# Earlier code whose finished recordings and proofs are still read. Its proofs have the same facts
# without the envelope. Nothing is played, continued or fitted under its name by this code.
EARLIER = {'fc0b8b75755b340b6633433c789dffaeb5f1662f281000b81e04c7f0fe521f1d': dict(
    revision='52e5426e4158b34be2e2a225127cae9f64ab4703',      # and 92702a5a, which has the same training/loop
    siege='4ba780ecc6c358bfa01471aad82fd559b7e78d0224f1e670f94ed9b4b0290399')}
DAMAGE = (OSError, EOFError, ValueError, KeyError, TypeError, zlib.error)


@lru_cache(maxsize=1)
def _here():
    """The part of pool.build_id that needs no simulator."""
    return dict(loop=pool._tree(Path(pool.__file__).resolve().parent), siege=siege.micro_id())


def producer(frozen, order):
    """'current', the revision of a registered earlier producer, or None. Needs no simulator."""
    code = order['code']
    require(digest(code) == frozen['engine'], 'the frozen order names other code than the study')
    pin = frozen['plan'].get('engine')
    if set(code) != {'sim', 'loop', 'siege'} or pin and code['sim'] != pin['build']:
        return None
    from training.referee_data import schema
    if code['sim'] == schema.PIN_V4['build'] and (pin != schema.PIN_V4 or code != schema.V4.sources):
        return None     # no legacy proof format on this engine
    mine = {k: code[k] for k in ('loop', 'siege')}
    if mine == _here():
        return 'current'
    known = EARLIER.get(code['loop'])
    return known['revision'] if known and known['siege'] == code['siege'] else None


def expected(frozen, order, job, summary, role, evidence=None):
    """The one proof this game can have in this role, or without evidence the part its summary decides."""
    require(role in FOLDERS, 'unknown kind of proof')
    out = dict(summary=digest(summary), match=summary['match'], ending=summary['ending'], branches=role == FORKS)
    if evidence is not None:
        body, groups = unseal(evidence['snapshot']), evidence['branches']
        starts = [p for p in evidence['probes'] if p['status'] == 'branched']
        require(digest(evidence['probes']) == digest(summary['probes']) and len(starts) == len(groups)
                and body['branch'] == summary['match'], 'the evidence of another game')
        out.update(snapshot=evidence['snapshot']['sha256'], frames=len(body['tape']), probes=len(starts),
                   decisions=len(evidence['decisions']), forks=sum(map(len, groups)) if role == FORKS else 0)
    if producer(frozen, order) != 'current':
        return out
    if evidence is not None:
        out['groups'] = [[p['start'], p['tick'], len(g), p['attempts']] for p, g in zip(starts, groups)
                         ] if role == FORKS else []
    return dict(out, schema=SCHEMA, role=role, study=digest(frozen), job=digest(job), code=order['code'])


def differs(found, wanted, *, whole=True):
    """Names of the fields that are missing, additional or other. Digests keep True and 1 apart."""
    if not isinstance(found, dict):
        return ['form']
    return sorted(k for k in ({*found, *wanted} if whole else wanted)
                  if k not in found or k not in wanted or digest(found[k]) != digest(wanted[k]))


def problem(home, frozen, order, job, summary, role, evidence=None):
    """None for a valid proof, 'missing', or why the file is no proof. `evidence` reads the recorded evidence."""
    path = Path(home)/'pilot'/FOLDERS[role]/f'{digest(job)}.json.gz'
    if not path.is_file():
        return 'missing'
    try:
        if producer(frozen, order) is None:
            return 'unknown-producer'
        wanted = expected(frozen, order, job, summary, role, evidence and evidence())
        other = differs(archive.read(path), wanted, whole=evidence is not None)
    except DAMAGE as e:
        return f'unreadable ({type(e).__name__})'
    return 'differs in '+', '.join(other) if other else None

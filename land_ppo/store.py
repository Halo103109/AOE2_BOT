"""Immutable research registration and append-only round ceilings."""
import re

from pi_match.runtime import _safe_path
from pi_parallel.store import TEMP, _sync
from pi_ppo import __main__ as producer
from pi_ppo_4628 import bridge
from training.loop import archive
from training.loop.protocol import digest, require

from . import plan

ROOT = 'pi-ppo.json.gz'  # Shared reservation name. The native reader checks the entire protocol.
ROUND = re.compile(r'round-([0-9]{6})')
REGISTRATION = re.compile(r'([0-9]{6})\.json\.gz')


def outside_archives(path, *, extra=()):
    """Shared read-only path guard. Also reject worktree files and dangling markers."""
    root = _safe_path(path)
    for folder in (root, *root.parents):
        for marker in ('.git', 'pi-ppo-resume.json.gz', 'land-ppo.json.gz', *extra):
            require(not (folder/marker).exists() and not (folder/marker).is_symlink(),
                    'choose a separate output outside checkouts and archives')
    return root


def output(path, *inputs, create=False):
    return bridge.output(outside_archives(path), *inputs, create=create)


def campaign_output(path):
    # The exact output owns its own .pi-owner-* lock. bridge.output rejects this
    # marker even on legitimate campaign restarts. Preserve all archive exclusions.
    root = outside_archives(path, extra=bridge._MARKERS)
    for folder in root.parents:
        marker = folder/'batch.json.gz'
        require(not marker.exists() and not marker.is_symlink()
                and not any(folder.glob('.pi-owner-*')), 'nested campaign or protected study')
    return root


def commit(path, value, create):
    key = digest(value)
    if create and not path.exists():
        archive.write(path, value)
        _sync(path.parent)
    archive.read(path, key)
    return key


def _numbers(folder):
    result = set()
    for path in folder.iterdir() if folder.exists() else ():
        if TEMP.fullmatch(path.name):
            continue
        match = REGISTRATION.fullmatch(path.name)
        require(match and int(match[1]) > 0, 'unexpected registration file')
        result.add(int(match[1]))
    return result


def register(root, p, attempts, *, create):
    require(p['schema'] == plan.SCHEMA and p['warm'] and 'reuse_214' not in p, 'wrong producer')
    names = {f.name for f in root.iterdir() if not TEMP.fullmatch(f.name)}
    require(names <= {ROOT, 'registration', 'ceilings', 'receipts'} | {n for n in names if ROUND.fullmatch(n)}
            and (ROOT in names or not names), 'foreign archive or missing protocol')
    producer._prepare(root, p, create and ROOT not in names)
    count = len(attempts)
    begun = {int(n[6:]) for n in names if ROUND.fullmatch(n)}
    saved = _numbers(root/'registration')
    ceilings = _numbers(root/'ceilings')
    receipts = _numbers(root/'receipts')
    require(saved == set(range(1, len(saved)+1)) and len(saved) <= count
            and receipts == set(range(1, len(receipts)+1)) and 0 <= len(begun)-len(receipts) <= 1
            and begun == set(range(1, len(begun)+1)) and len(begun) <= max(ceilings, default=0) <= len(saved),
            'missing registration or shrinking round budget')
    for step in begun:
        review = root/f'round-{step:06}/review.json.gz'
        require(step not in receipts or review.is_file(), 'gap in review chain')
        if review.is_file() and archive.read(review)['decision'] == 'stop-no-outcome-contrast':
            require(count == len(saved) and step == len(begun), 'cannot extend a stopped study')
    prior = None
    for attempt in attempts:
        i = attempt['round']
        value = dict(protocol=digest(p), previous=prior, **attempt)
        prior = commit(root/'registration'/f'{i:06}.json.gz', value, create)
        if i in ceilings or i == count:
            receipt = dict(protocol=digest(p), registration=prior, budget=plan.budget(i))
            commit(root/'ceilings'/f'{i:06}.json.gz', receipt, create)
    if create:
        _sync(root)
    return prior

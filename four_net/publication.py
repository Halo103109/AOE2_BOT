"""Immutable receipts for standard games. Only summary commits a successful publication."""
from pi_match.contract import ordered_profile
from pi_parallel.store import TEMP
from training.loop import archive
from training.loop.protocol import digest, fingerprint, require

from . import standard, terminal

INTENT = 'publication.json.gz'
FAILURE = 'failure.json.gz'
ISOLATED = 'quarantine/receipt.json.gz'
PARTS = ('evidence', 'recording', 'summary')


def empty(folder):
    return not folder.exists() or all(p.is_file() and TEMP.fullmatch(p.name) for p in folder.iterdir())


def failure_marker(folder):
    return next((folder/name for name in (FAILURE, ISOLATED) if (folder/name).exists()), None)


def intent(folder, actors, job, options, hashes, manifest):
    require(fingerprint(manifest) or (job['case']['name'] != standard.SCOPE and manifest is None),
            'invalid publication manifest')
    require(set(hashes) == set(PARTS) and all(map(fingerprint, hashes.values())), 'invalid publication hashes')
    return dict(version='ab.standard-land.publication.v1', artifact=folder.name, job=digest(job),
                seed=job['seed'], pool=actors.identity, engine=actors.engine, manifest=manifest,
                controllers=[actors.entries[name]['controller']['sha256'] for name in job['actors']],
                profile=ordered_profile(options['rules'], options['book']), hashes=hashes)


def check(folder, actors, job, options, summary, manifest=None):
    """Standard games need an intent bound to the caller's approved manifest."""
    path = folder/INTENT
    land = job['case']['name'] == standard.SCOPE
    if land:
        require(path.is_file() and not path.is_symlink(), 'missing standard game publication')
    elif not path.exists():
        return
    receipt = archive.read(path)
    if not land and manifest is None:
        manifest = receipt['manifest']
    hashes = dict(summary=digest(summary), evidence=summary['evidence'], recording=summary['recording'])
    require(digest(receipt) == digest(intent(folder, actors, job, options, hashes, manifest)),
            'changed game publication')


def interrupted(folder, actors, job, options):
    """Only a validated prefix may resume. Never infer a transaction from loose documents."""
    receipt = archive.read(folder/INTENT)
    hashes, manifest = receipt['hashes'], receipt['manifest']
    require(digest(receipt) == digest(intent(folder, actors, job, options, hashes, manifest)), 'foreign game publication')
    files = {p.name for p in folder.iterdir() if not TEMP.fullmatch(p.name)}
    saved = [name for name in PARTS[:2] if name+'.json.gz' in files]
    require(saved == list(PARTS[:len(saved)]) and files == {INTENT, *(n+'.json.gz' for n in saved)},
            'quarantined conflicting game publication')
    tape = None
    for name in saved:
        value = archive.read(folder/(name+'.json.gz'), hashes[name])
        if name == 'evidence':
            tape = terminal.native(value)['body']['tape']
    # Without a saved tape the worker must be charged as a new start.
    return dict(receipt=digest(receipt), saved=saved, manifest=manifest, kind='replay' if tape else 'new'), tape


def isolate(folder, fail, raw):
    """Make rejection durable before saving any possibly inconsistent documents."""
    if raw is not None:
        fail['quarantine'] = {k: digest(v) for k, v in raw.items()}
        archive.write(folder/ISOLATED, fail)
        for name in PARTS:
            archive.write(folder/'quarantine'/(name+'.json.gz'), raw[name])
    archive.write(folder/FAILURE, fail)


def failure(folder, job, actors):
    require(not (folder/'summary.json.gz').exists(), 'conflicting job receipts')
    marker = failure_marker(folder)
    complete = marker == folder/FAILURE
    fail = archive.read(marker)
    require(digest(fail['job']) == digest(job) and fail['pool'] == actors.identity
            and fail['status'] == 'failure', 'unbound failure')
    if (folder/'quarantine').exists() or 'quarantine' in fail:
        if (folder/ISOLATED).exists():
            archive.read(folder/ISOLATED, digest(fail))
        pins = fail['quarantine']
        require(set(pins) == set(PARTS) and all(map(fingerprint, pins.values())), 'incomplete quarantine')
        saved = {}
        for name, key in pins.items():
            path = folder/'quarantine'/(name+'.json.gz')
            if complete or path.exists():
                archive.read(path, key)
                saved[name] = key
        if not complete:
            fail = dict(fail, quarantine=saved, phase='interrupted-quarantine')
    return fail

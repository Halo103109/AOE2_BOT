"""The history reader has a positive list of public paths, including empty directories.

Discover by directory fd. Only the protocol, order and public dataset indexes supply
names, and only after checking the frozen plan. Never descend into other partitions.
"""
import gzip
import json
import re
import stat
from types import SimpleNamespace

from . import closure, safeio, source
from .source import require


def homes(base, name):
    require(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}', name),
            'invalid study name')
    matches = [base/n for n in safeio.children(base) if n.startswith(name+'-')]
    require(len(matches) <= 1 and all(re.fullmatch(re.escape(name)+'-[0-9a-f]{16}', p.name)
                                      and stat.S_ISDIR(safeio.info(p).st_mode) for p in matches),
            f'unexpected history directory for {name}')
    return matches


def metadata(producer, path, stamp, expected=None):
    with safeio.reader(path, stamp) as f, gzip.GzipFile(fileobj=f) as gz:
        return producer.protocol.unseal(json.load(gz), expected)


def public(part, home, *, plan=None, layouts=None):
    """Inventory a diagnostic cell, or just the game/proof inputs of the growing formal archive."""
    prod = part.source
    diagnostic = plan is not None
    found = {}

    def scan(folder, directories=(), files=(), pattern=None):
        require(folder in found, f'missing history directory {folder}')
        stamp = found[folder]
        require(stamp[0], f'unsafe history directory {folder}')
        for name in safeio.children(folder, stamp):
            path = folder/name
            isdir = name in directories
            require(isdir or name in files or pattern and re.fullmatch(pattern, name),
                    f'unexpected history path {path}')
            st = safeio.info(path)
            require(stat.S_ISDIR(st.st_mode) == isdir, f'unsafe history path {path}')
            found[path] = safeio.stamp(st)

    found[home] = safeio.stamp(safeio.info(home))
    pilot, ref = home/'pilot', home/'reference'
    scan(home, ['pilot', 'reference'] if diagnostic else ['pilot', 'reference', 'open'], ['protocol.json.gz'])
    scan(pilot, source.FOLDERS.values(), ['order.json.gz'])
    if ref in found:
        scan(ref, source.SPLITS)
    if diagnostic or part.run is None:
        # Cache the derived *names* for this call only. Snapshot still hashes all actual
        # contents and compares directory identities on every pass.
        require(all(home/n in found for n in source.COPIES), 'missing frozen history controls')
        identity = tuple(found[home/n] for n in source.COPIES)
        if layouts.get(home, (None,))[0] != identity:
            frozen, order = (metadata(prod, home/n, found[home/n]) for n in source.COPIES)
            jobs = prod.pilot._jobs(frozen)
            if not diagnostic:
                plan = part.frozen['plan']
            require(frozen['plan'] == plan and home.name == plan['name']+'-'+prod.digest(frozen)[:16]
                    and {k: v for k, v in order.items() if k != 'code'} == prod.pilot._order(frozen, jobs)
                    and prod.digest(order['code']) == frozen['engine']
                    and (prod.proofs is None or prod.proofs.producer(frozen, order) is not None),
                    'unexpected history identity')
            # Ask the producer for its own public recording options without starting an engine.
            study = SimpleNamespace(config=plan, id=prod.digest(frozen), book=frozen['book'], rules=frozen['rules'],
                                    pool=lambda: None, reference_jobs=lambda split: [])
            run = prod.tool.Experiment(study, part.base)
            opts = {s: prod.proof.planned_options(run, s) for s in source.SPLITS}
            folders = {prod.digest(j): ref/j['split']/'games'/prod.digest(
                dict(pool=frozen['pool'], job=j, options=opts[j['split']])) for j in jobs}
            layouts[home] = identity, folders
        folders = layouts[home][1]
    else:
        folders = {k: home/part.folder(i) for i, k in enumerate(part.keys, 1)}

    keep = set()
    for split in source.SPLITS:
        root = ref/split
        if root not in found:
            continue
        scan(root, ['games', 'datasets'], [source.SCHEDULE, 'counts.json.gz', 'results.json.gz'])
        games = root/'games'
        keep.update([games, root/source.SCHEDULE])
        if games in found:
            names = {f.name for f in folders.values() if f.parent == games}
            scan(games, names)
            for name in names:
                if games/name in found:
                    scan(games/name, files=source.FILES, pattern=r'failed-[0-9a-f]{64}\.json\.gz')
        # A closed diagnostic partition belongs to the immutable decision. Formal
        # closure files are outside the game survey and may be written after it.
        datasets = root/'datasets'
        if diagnostic and datasets in found:
            tasks = closure.split_tasks(split)
            scan(datasets, tasks)
            for task in tasks:
                folder = datasets/task
                if folder not in found:
                    continue
                index = folder/'index.json.gz'
                found[index] = safeio.stamp(safeio.info(index))
                if layouts.get(index, (None,))[0] != found[index]:
                    doc = metadata(prod, index, found[index])
                    require(doc['task'] == task and doc['split'] == split
                            and all(prod.protocol.fingerprint(c['key']) for c in doc['chunks']),
                            'wrong diagnostic dataset')
                    layouts[index] = found[index], {c['key']+'.json.gz' for c in doc['chunks']}
                scan(folder, files=layouts[index][1] | {index.name})

    proofs = {key+'.json.gz' for key, folder in folders.items() if folder/'summary.json.gz' in found}
    for name in source.FOLDERS.values():
        folder = pilot/name
        if folder in found:
            scan(folder, files=proofs)
            keep.add(folder)
    if diagnostic:
        return found
    return {p: st for p, st in found.items() if p in keep or p.parent in keep or p.parent.parent in keep}

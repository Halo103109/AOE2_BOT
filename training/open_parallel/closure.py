"""Single-read, parallelizable partition closure with strict coordinator-side verification.

Produces byte-for-byte identical schedule/results/datasets/counts artifacts to Experiment._reference,
reading recording.json.gz once per game instead of four times while executing every check of
archive._execute, shards.build and DiskData.validate on the real bytes.

Security boundary:
- Helper processes only produce staged shards inside their temporary directory.
- Before ANY file is written or linked into the study directory, the coordinator independently reads
  each game's real summary.json.gz and recording.json.gz, cryptographically verifies every staged
  shard against the exact expected shard assembled from those real recordings, checks all helper
  metadata and cross-chunk invariants, and rejects any tampered, replaced, missing, extra or symlinked
  helper output without publishing a single artifact.
"""
from __future__ import annotations

from pathlib import Path

from . import ledger, source


def split_tasks(split):
    return ('value',) if split == 'calibration' else ('value', 'clone', 'q')


def _ordinary_staged(shard_root, rel, task, key):
    """Verify `rel` names an ordinary non-symlink shard file strictly below `shard_root`."""
    expected_rel = f'{task}/{key}.json.gz'
    source.require(isinstance(rel, str) and rel == expected_rel, f'unexpected staged shard path: {rel}')
    root_real = Path(shard_root).resolve()
    task_dir = Path(shard_root)/task
    staged_path = task_dir/f'{key}.json.gz'
    source.require(not task_dir.is_symlink() and not staged_path.is_symlink() and staged_path.is_file()
                   and staged_path.resolve() == root_real/task/f'{key}.json.gz',
                   f'invalid or non-ordinary staged shard: {rel}')
    return staged_path


def build_game_shards(part, split, tasks, position, shard_root):
    """Verify one recorded game once and build+read-back-verify its shards into shard_root."""
    prod = part.source
    archive, digest, shards_mod, data_mod, games_mod = (
        prod.archive, prod.digest, prod.shards, prod.data, prod.games)
    study = part.run.study
    pool = part.pool()
    salt = part.run.p['salt']
    engine = study.engine
    job = part.jobs[position-1]
    folder = part.home/part.folder(position)

    # Exact archive._execute cached verification checks.
    summary = archive.read(folder/'summary.json.gz')
    source.require(summary['job'] == job and summary['pool'] == pool.identity
                   and summary['engine'] == pool.engine and summary['artifact'] == folder.name,
                   'cached job mismatch')
    archive.read(folder/'evidence.json.gz', summary['evidence'])
    inputs = archive.read(folder/'recording.json.gz', summary['recording'])

    source.require(summary['engine'] == engine and job['split'] == split and job['salt'] == salt,
                   'conflicting source game')
    src_meta = dict(family=job['family'], match=summary['match'], seed=job['seed'],
                    split=split, source=summary['source'])
    per_task = {}
    for task in tasks:
        if task == 'q' and not any(v['status'] == 'branched' for v in summary['probes']):
            per_task[task] = dict(empty=src_meta)
            continue
        shard = games_mod.assemble(task, [dict(summary=summary, inputs=inputs)],
                                   reference=study.reference, salt=salt, engine=engine,
                                   split=split, behavior=None)
        stats = data_mod.validate(shard)
        source.require(stats['attempted_families'] == 1
                       and all(a['family'] == job['family'] and a['match'] == summary['match']
                               and a['seat'] == job['seat'] for a in shard['audits']),
                       'unexpected family boundary')
        key = digest(shard)
        rel = f'{task}/{key}.json.gz'
        out_path = Path(shard_root)/rel
        archive.write(out_path, shard)
        # Read back and verify the written shard file, matching DiskData.validate per-chunk checks.
        disk_shard = archive.read(out_path, key)
        groups = shards_mod._groups(disk_shard)
        source.require(
            disk_shard['reference'] == study.reference and disk_shard['engine'] == engine
            and disk_shard['task'] == task and disk_shard['salt'] == salt
            and disk_shard['split'] == split and disk_shard['behavior'] is None
            and disk_shard['audits'] == shard['audits'] and groups == shards_mod._groups(shard)
            and all(a['family'] == src_meta['family'] and a['seed'] == src_meta['seed']
                    and a['match'] == src_meta['match'] for a in disk_shard['audits']),
            'shard metadata drift')
        v_stats = data_mod.validate(disk_shard, for_fit=False)
        source.require(stats == v_stats, 'shard counts changed')
        per_task[task] = dict(
            chunk=dict(**src_meta, key=key, groups=groups, stats=stats, audits=shard['audits']),
            stats=v_stats, file=rel, desc=ledger.describe(out_path),
        )
        del disk_shard
        del shard
    del inputs
    return dict(position=position, summary=summary, tasks=per_task)


def verify_staged_game(part, split, tasks, position, helper_item, shard_root, *, evidence_checked=False):
    """Independently verify one helper-built game against the real recording before any publication."""
    prod = part.source
    archive, digest, shards_mod, data_mod, games_mod = (
        prod.archive, prod.digest, prod.shards, prod.data, prod.games)
    study = part.run.study
    pool = part.pool()
    salt = part.run.p['salt']
    engine = study.engine
    job = part.jobs[position-1]
    folder = part.home/part.folder(position)

    source.require(isinstance(helper_item, dict) and helper_item.get('position') == position
                   and isinstance(helper_item.get('tasks'), dict)
                   and set(helper_item['tasks']) == set(tasks),
                   f'malformed closure helper result for position {position}')

    summary, _, real_folder = part._state_of(position)
    source.require(summary is not None and real_folder == folder
                   and summary['job'] == job and summary['pool'] == pool.identity
                   and summary['engine'] == pool.engine == engine and summary['artifact'] == folder.name
                   and job['split'] == split and job['salt'] == salt,
                   f'closure source game mismatch for position {position}')
    source.require('summary' in helper_item and digest(helper_item['summary']) == digest(summary),
                   f'closure helper summary mismatch for position {position}')
    if not evidence_checked:
        archive.read(folder/'evidence.json.gz', summary['evidence'])
    inputs = archive.read(folder/'recording.json.gz', summary['recording'])

    src_meta = dict(family=job['family'], match=summary['match'], seed=job['seed'],
                    split=split, source=summary['source'])
    verified_tasks = {}
    for task in tasks:
        item = helper_item['tasks'][task]
        source.require(isinstance(item, dict), f'malformed closure task item for {task}')
        expect_empty = task == 'q' and not any(v['status'] == 'branched' for v in summary['probes'])
        if expect_empty:
            source.require(set(item) == {'empty'} and digest(item['empty']) == digest(src_meta),
                           f'closure helper untriggered mismatch for position {position}/{task}')
            verified_tasks[task] = dict(empty=src_meta)
            continue

        source.require('empty' not in item and {'chunk', 'stats', 'file', 'desc'} <= set(item),
                       f'closure helper missing shard fields for position {position}/{task}')
        expected_shard = games_mod.assemble(task, [dict(summary=summary, inputs=inputs)],
                                            reference=study.reference, salt=salt, engine=engine,
                                            split=split, behavior=None)
        expected_key = digest(expected_shard)
        staged_path = _ordinary_staged(shard_root, item['file'], task, expected_key)
        actual_desc = ledger.describe(staged_path)
        source.require(actual_desc == item['desc'], f'staged shard changed: {item["file"]}')
        # Cryptographically unseal the staged shard against the exact expected shard digest.
        disk_shard = archive.read(staged_path, expected_key)
        groups = shards_mod._groups(disk_shard)
        source.require(
            disk_shard['reference'] == study.reference and disk_shard['engine'] == engine
            and disk_shard['task'] == task and disk_shard['salt'] == salt
            and disk_shard['split'] == split and disk_shard['behavior'] is None
            and disk_shard['audits'] == expected_shard['audits']
            and groups == shards_mod._groups(expected_shard)
            and all(a['family'] == src_meta['family'] and a['seed'] == src_meta['seed']
                    and a['match'] == src_meta['match'] and a['seat'] == job['seat']
                    for a in disk_shard['audits']),
            'shard metadata drift')
        v_stats = data_mod.validate(disk_shard, for_fit=False)
        source.require(v_stats['attempted_families'] == 1, 'unexpected family boundary')
        expected_chunk = dict(**src_meta, key=expected_key, groups=groups, stats=v_stats,
                              audits=disk_shard['audits'])
        source.require(digest(item['chunk']) == digest(expected_chunk)
                       and digest(item['stats']) == digest(v_stats),
                       f'closure helper metadata mismatch for position {position}/{task}')
        verified_tasks[task] = dict(chunk=expected_chunk, stats=v_stats, file=item['file'], desc=actual_desc)
        del disk_shard
        del expected_shard
    del inputs
    return dict(position=position, summary=summary, tasks=verified_tasks)


def publish_partition(coord, part, split, tasks, results_by_pos, shard_roots, *, trusted_local=False):
    """Verify all staged shards and cross-chunk invariants BEFORE publishing a single file to the study."""
    prod = part.source
    archive, digest, shards_mod, data_mod, comparison_mod, splits_mod = (
        prod.archive, prod.digest, prod.shards, prod.data, prod.comparison, prod.splits)
    study = part.run.study
    salt = part.run.p['salt']
    engine = study.engine
    root = part.home/'reference'/split
    positions = part._split_positions[split]

    source.require(set(results_by_pos) == set(positions) and set(shard_roots) == set(positions),
                   'closure results do not match partition positions')

    part.claim()
    coord._unmoved()

    # Phase 1: Complete verification in memory with ZERO writes to part.home.
    verified = {}
    for pos in positions:
        if trusted_local:
            item = results_by_pos[pos]
            source.require(isinstance(item, dict) and item.get('position') == pos
                           and isinstance(item.get('tasks'), dict)
                           and set(item['tasks']) == set(tasks),
                           f'malformed local closure result for position {pos}')
            verified[pos] = item
        else:
            folder = part.home/part.folder(pos)
            ev_checked = bool(coord.evidence is not None and coord.evidence.holds(part, pos, folder))
            verified[pos] = verify_staged_game(
                part, split, tasks, pos, results_by_pos[pos], shard_roots[pos],
                evidence_checked=ev_checked)

    summaries = [verified[pos]['summary'] for pos in positions]
    source.require(summaries and len({s['match'] for s in summaries}) == len(summaries), 'duplicate games')

    planned = []
    for task in tasks:
        directory = root/'datasets'/task
        chunks, empty, stats_list, links = [], [], [], []
        for pos in positions:
            item = verified[pos]['tasks'][task]
            if 'empty' in item:
                empty.append(item['empty'])
                continue
            key = item['chunk']['key']
            staged_path = _ordinary_staged(shard_roots[pos], item['file'], task, key)
            source.require(ledger.describe(staged_path) == item['desc'], f'staged shard changed: {item["file"]}')
            final_path = directory/f'{key}.json.gz'
            if final_path.exists():
                coord._same(staged_path, final_path)
            links.append((staged_path, final_path, item['desc'], item['file']))
            chunks.append(item['chunk'])
            stats_list.append(item['stats'])

        index = dict(schema=shards_mod.SCHEMA, task=task, reference=study.reference, engine=engine,
                     split=split, salt=salt, behavior=None, chunks=chunks, untriggered=empty,
                     results=digest(summaries))

        # Global cross-chunk checks BEFORE publishing anything.
        sources = chunks + empty
        source.require(len({s['match'] for s in sources}) == len(sources)
                       and all(s['split'] == split for s in sources),
                       'duplicate games or mixed partitions')
        all_audits = [a for c in chunks for a in c['audits']]
        keys = set()
        for a in all_audits:
            k = (a['start'] if task == 'q' else a['match'], a['seat'])
            source.require(k not in keys, 'duplicated trajectory or intervention')
            keys.add(k)
        if all_audits:
            source.require(stats_list and len({s['source'] for s in stats_list}) == 1,
                           'no consistent records, inspect triggers')
            splits_mod.check(all_audits + sources, salt=salt)
            if task == 'q':
                data_mod._one_ending(all_audits)
        planned.append((task, directory, index, stats_list, links))

    # Phase 2: All checks passed. Re-verify claim and source immutability, then publish atomically.
    part.claim()
    coord._unmoved()
    coord._spare()
    part.check_migration()
    archive.write(root/source.SCHEDULE, part.schedule(split))
    part.check_migration()
    archive.write(root/'results.json.gz', summaries)

    reports = {}
    for task, directory, index, stats_list, links in planned:
        for staged_path, final_path, expected_desc, rel in links:
            coord._spare()
            source.require(staged_path.is_file() and not staged_path.is_symlink()
                           and ledger.describe(staged_path) == expected_desc,
                           f'staged shard changed: {rel}')
            if final_path.exists():
                coord._same(staged_path, final_path)
            coord._link(staged_path, final_path)
            coord._same(staged_path, final_path)
            if staged_path.exists() and staged_path.samefile(final_path):
                staged_path.unlink()

        coord._spare()
        part.check_migration()
        archive.write(directory/'index.json.gz', index)
        ds = shards_mod.open_index(directory)
        if not ds['audits']:
            reports[task] = dict(samples=0, reason='no alternative at any probe')
            continue
        sources = ds.index['chunks'] + ds.index['untriggered']
        groups = {s['family'] for s in sources}
        reports[task] = dict(
            families=ds['rows'].effective, attempted_families=len(groups),
            untriggered=len(ds.index['untriggered']), episodes=len(ds['audits']),
            samples=len(ds['rows']), source=stats_list[0]['source'],
            censored=sum(c['censored'] for c in stats_list),
            **(comparison_mod.counts(ds['audits']) if task == 'q' else {}),
        )

    coord._spare()
    part.check_migration()
    archive.write(root/'counts.json.gz', reports)
    return reports

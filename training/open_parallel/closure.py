"""Single-read, parallelizable partition closure with strict single-coordinator publishing.

Produces byte-for-byte identical schedule/results/datasets/counts artifacts to Experiment._reference,
reading recording.json.gz once per game instead of four times while executing every check of
archive._execute, shards.build and DiskData.validate on the real bytes.
"""
from __future__ import annotations

from pathlib import Path

from . import ledger, source


def split_tasks(split):
    return ('value',) if split == 'calibration' else ('value', 'clone', 'q')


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


def publish_partition(coord, part, split, tasks, results_by_pos, shard_roots):
    """Publish verified staged shards, indexes, results and counts as the sole coordinator writer."""
    prod = part.source
    archive, digest, shards_mod, data_mod, comparison_mod, splits_mod = (
        prod.archive, prod.digest, prod.shards, prod.data, prod.comparison, prod.splits)
    study = part.run.study
    salt = part.run.p['salt']
    engine = study.engine
    root = part.home/'reference'/split
    positions = part._split_positions[split]

    part.claim()
    coord._unmoved()
    archive.write(root/source.SCHEDULE, part.schedule(split))

    summaries = [results_by_pos[pos]['summary'] for pos in positions]
    source.require(summaries and len({s['match'] for s in summaries}) == len(summaries), 'duplicate games')
    archive.write(root/'results.json.gz', summaries)

    reports = {}
    for task in tasks:
        directory = root/'datasets'/task
        chunks, empty, stats_list = [], [], []
        for pos in positions:
            item = results_by_pos[pos]['tasks'][task]
            if 'empty' in item:
                empty.append(item['empty'])
                continue
            staged_path = Path(shard_roots[pos])/item['file']
            source.require(staged_path.is_file() and ledger.describe(staged_path) == item['desc'],
                           f'staged shard changed: {item["file"]}')
            final_path = directory/f'{item["chunk"]["key"]}.json.gz'
            if final_path.exists():
                coord._same(staged_path, final_path)
            coord._link(staged_path, final_path)
            coord._same(staged_path, final_path)
            if staged_path.exists() and staged_path.samefile(final_path):
                staged_path.unlink()
            chunks.append(item['chunk'])
            stats_list.append(item['stats'])

        index = dict(schema=shards_mod.SCHEMA, task=task, reference=study.reference, engine=engine,
                     split=split, salt=salt, behavior=None, chunks=chunks, untriggered=empty,
                     results=digest(summaries))
        archive.write(directory/'index.json.gz', index)
        ds = shards_mod.open_index(directory)
        if not ds['audits']:
            reports[task] = dict(samples=0, reason='no alternative at any probe')
            continue

        # Global cross-chunk checks matching DiskData.validate(for_fit=False) + data.validate(ds).
        sources = ds.index['chunks'] + ds.index['untriggered']
        source.require(len({s['match'] for s in sources}) == len(sources)
                       and all(s['split'] == split for s in sources),
                       'duplicate games or mixed partitions')
        keys = set()
        for chunk in ds.index['chunks']:
            for a in chunk['audits']:
                k = (a['start'] if task == 'q' else a['match'], a['seat'])
                source.require(k not in keys, 'duplicated trajectory or intervention')
                keys.add(k)
        source.require(stats_list and len({s['source'] for s in stats_list}) == 1,
                       'no consistent records, inspect triggers')
        splits_mod.check(ds['audits'] + sources, salt=salt)
        if task == 'q':
            data_mod._one_ending(ds['audits'])
        groups = {s['family'] for s in sources}
        reports[task] = dict(
            families=ds['rows'].effective, attempted_families=len(groups),
            untriggered=len(ds.index['untriggered']), episodes=len(ds['audits']),
            samples=len(ds['rows']), source=stats_list[0]['source'],
            censored=sum(c['censored'] for c in stats_list),
            **(comparison_mod.counts(ds['audits']) if task == 'q' else {}),
        )

    archive.write(root/'counts.json.gz', reports)
    return reports

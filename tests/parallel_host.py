"""The real parallel and original commands in a process of their own, in the world where only the clock runs.

    python tests/parallel_host.py WORLD.json parallel|original|bench ARGUMENTS...

The world file decrees results by opening and delays, failures or deaths by game, so that a test can say
which worker finishes first. A game is named SEED-MIRROR. One that waits goes on when its file exists.
dies_after_links kills the coordinator while it publishes. small_disk and faults decree the file system of the
coordinator, see below. Nothing ever fills a real disk. Only simulator, sheet folder and engine check are
replaced. Scheduling, recording, checking, publishing and proving are the real code.
"""
from fnmatch import fnmatch
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve()


def by_path(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def taken(root):
    """(bytes, inodes) that this folder really takes on its file system, a hard-linked file only once."""
    seen, stack = {}, [str(root)]
    while stack:
        path = stack.pop()
        try:
            info = os.lstat(path)
            seen[info.st_ino] = info.st_blocks*512
            if os.path.isdir(path) and not os.path.islink(path):
                stack.extend(e.path for e in os.scandir(path))
        except FileNotFoundError:
            pass
    return sum(seen.values()), len(seen)


def small_disk(disk):
    """The coordinator reads a disk with only this much left, less whatever is really written below root.

    drops: other programs take `bytes` or `inodes` as soon as a file matching `when` exists, for good.
    low: file that gets the least ever left, looked at after every fsync and link of the coordinator.
    """
    root, host = Path(disk['root']), sys.modules['open_parallel.coordinator']
    begin, happened, least = taken(root), set(), [None, None]

    def left():
        now = taken(root)
        for i, drop in enumerate(disk.get('drops', ())):
            if i not in happened and any(root.glob(drop['when'])):
                happened.add(i)
        out = []
        for k, name in enumerate(('bytes', 'inodes')):
            gone = sum(disk['drops'][i].get(name, 0) for i in happened)
            out.append(max(0, disk.get(name, 1 << 50)-(now[k]-begin[k])-gone))
            least[k] = out[k] if least[k] is None else min(least[k], out[k])
        return out
    host._disk_free, host._inodes_free = lambda *_: left()[0], lambda *_: left()[1]
    if disk.get('low'):
        def looked(work):
            def call(*args, **kwargs):
                out = work(*args, **kwargs)
                left()
                Path(disk['low']).write_text(json.dumps(least))
                return out
            return call
        os.fsync, os.link = looked(os.fsync), looked(os.link)


def fault(at):
    """The matching call of the coordinator fails with this errno, or this signal arrives just before it."""
    work, left = getattr(os, at['op']), [at.get('skip', 0), at.get('times', 1)]

    def call(*args, **kwargs):
        path = os.readlink(f'/proc/self/fd/{args[0]}') if at['op'] == 'fsync' else str(args[-1])
        if fnmatch(path, at['match']):
            if left[0]:
                left[0] -= 1
            elif left[1]:
                left[1] -= 1
                if 'signal' in at:
                    os.kill(os.getpid(), at['signal'])
                else:
                    raise OSError(at['errno'], os.strerror(at['errno']), path)
        return work(*args, **kwargs)
    setattr(os, at['op'], call)


def decree(world, producer):
    """Install the world into the modules of whichever producer was loaded."""
    from sim.session import Session
    from training.loop import archive, engines, proof
    still = by_path('still_engine', HERE.with_name('still_engine.py'))
    if world.get('sheets'):
        producer.sheets.FOLDER = Path(world['sheets'])
    engines.checkout = lambda *_: None

    if world.get('real_sim'):
        pass
    elif world.get('real_short_end'):
        orig_step = Session.step
        cutoff_s = float(world['real_short_end'])

        def step(self, orders=None, *, ticks=None):
            turn = orig_step(self, orders=orders, ticks=ticks)
            if not self.done and self._world.tick >= round(cutoff_s * self._world.hz):
                from training.loop.protocol import digest
                seed = self._world.seed
                if seed in world.get('timeout', []):
                    self._world.outcome = dict(status='timeout', winners=[])
                else:
                    # Deterministic outcome from real executed turn log so genuine Q-fork action differences
                    # produce reproducible real Q-fork contrasts across both play and proof.prove replay.
                    probe_orders = []
                    for entry in self._log:
                        if entry['orders']:
                            probe_orders.append(entry['orders'])
                    sig = digest([seed, probe_orders])
                    # Contrast the two branches deterministically using the final checkpoint + orders.
                    winner = 1 + (int(sig[:2], 16) % 2)
                    self._world.outcome = dict(status='win', winners=[winner])
                turn = self.turn
            return turn
        Session.step = step
    else:
        def step(self, orders=None, *, ticks=None):
            seed, late = self._world.seed, self._world.limit/self._world.hz
            if seed in world.get('timeout', []):
                return still._step(late, 'timeout', ())(self, orders, ticks=ticks)
            end_s = world.get('end_s', 18)
            return still._step(end_s, 'win', (1+(seed+1) % 2,))(self, orders, ticks=ticks)
        Session.step = step

    def around(work, name):
        def call(*args, **kwargs):
            job = next(a['job'] if 'job' in a else a for a in args if isinstance(a, dict))
            key = f'{job["seed"]}-{int(job["reverse"])}'
            time.sleep(world.get('slow', {}).get(key, 0))
            while key in world.get('waits', {}) and not Path(world['waits'][key]).exists():
                time.sleep(.1)
            if key in world.get(name+'_dies', []):
                os.kill(os.getpid(), signal.SIGKILL)
            if key in world.get(name+'_fails', []):
                raise RuntimeError('decreed failure')
            return work(*args, **kwargs)
        return call
    archive.play, proof.prove = around(archive.play, 'play'), around(proof.prove, 'prove')
    if world.get('parent_fails'):
        orig_setup = producer.games.setup

        def setup_fail(pool, job, *args, **kwargs):
            key = f'{job["seed"]}-{int(job["reverse"])}'
            if key in world.get('parent_fails', []):
                raise RuntimeError('decreed failure')
            return orig_setup(pool, job, *args, **kwargs)
        producer.games.setup = setup_fail
    if world.get('cpus') is not None:
        sys.modules['open_parallel.guard'].cpus = lambda c=world['cpus']: c
        sys.modules['open_parallel.guard'].cpu_slots = lambda c=world['cpus']: c
    if world.get('cpu_slots') is not None:
        sys.modules['open_parallel.guard'].cpu_slots = lambda c=world['cpu_slots']: c
    if world.get('memory_bytes') is not None:
        sys.modules['open_parallel.guard'].memory = lambda m=world['memory_bytes']: m
    if world.get('disk_bytes') is not None:
        sys.modules['open_parallel.coordinator']._disk_free = lambda *_, d=world['disk_bytes']: d
    if sys.argv[2:4] != ['parallel', 'worker'] and not getattr(decree, 'once', False):
        decree.once = True                      # the first producer is loaded before anything is read or written
        if world.get('small_disk'):
            small_disk(world['small_disk'])
        for at in world.get('faults', ()):
            fault(at)
    if world.get('helper_min_bytes') is not None:
        sys.modules['open_parallel.coordinator'].HELPER_MIN_BYTES = world['helper_min_bytes']
    if world.get('dies_after_links'):
        host, left = sys.modules['open_parallel.coordinator'].Coordinator, [world['dies_after_links']]
        link = host._link

        def last(self, staged, final):
            link(self, staged, final)
            left[0] -= 1
            if not left[0]:
                os.kill(os.getpid(), signal.SIGKILL)
        host._link = last


def main():
    path, command, *args = sys.argv[1:]
    world = json.loads(Path(path).read_bytes())
    cli = by_path('loop_open_parallel', HERE.parents[1]/'tools/loop_open_parallel.py')
    source = cli.package().source
    begin = source.Source.__init__

    def init(self, *args, **kwargs):
        begin(self, *args, **kwargs)
        decree(world, self)
    source.Source.__init__ = init
    if command == 'parallel':
        worker_mod = cli.package().worker
        branching_mod = cli.package().branching
        if world.get('parent_after_probe_waits'):
            orig_dump = cli.package().branching.ledger.dump

            def wait_after_probe_dump(p, val):
                orig_dump(p, val)
                if isinstance(val, dict) and val.get('schema') == branching_mod.PROBE_SCHEMA:
                    if val.get('probe_idx') == 0:
                        wait_file = world['parent_after_probe_waits'].get(str(val.get('position')))
                        while wait_file and not Path(wait_file).exists():
                            time.sleep(.05)
            branching_mod.ledger.dump = wait_after_probe_dump
        if any(world.get(k) for k in ('parent_slow', 'parent_waits', 'parent_dies', 'parent_error')):
            for fname in ('run_collect_parent', 'run_replay_parent'):
                orig_fn = getattr(branching_mod, fname)

                def wrap_parent(part, position, run_dir, *a, _orig=orig_fn, **kw):
                    job = part.jobs[position-1]
                    key = f'{job["seed"]}-{int(job["reverse"])}'
                    time.sleep(world.get('parent_slow', {}).get(key, 0))
                    while key in world.get('parent_waits', {}) and not Path(world['parent_waits'][key]).exists():
                        time.sleep(.1)
                    if key in world.get('parent_dies', []):
                        os.kill(os.getpid(), signal.SIGKILL)
                    if key in world.get('parent_error', []):
                        raise RuntimeError('decreed parent error')
                    return _orig(part, position, run_dir, *a, **kw)
                setattr(branching_mod, fname, wrap_parent)
        if any(world.get(k) for k in ('branch_slow', 'branch_waits', 'branch_dies', 'branch_fails')):
            for fname in ('run_collect_branch', 'run_replay_branch'):
                orig_fn = getattr(branching_mod, fname)

                def wrap_branch(part, position, run_dir, task, _orig=orig_fn):
                    job = part.jobs[position-1]
                    key = f'{job["seed"]}-{int(job["reverse"])}-p{task["probe_idx"]}-c{task["choice_idx"]}'
                    time.sleep(world.get('branch_slow', {}).get(key, 0))
                    while key in world.get('branch_waits', {}) and not Path(world['branch_waits'][key]).exists():
                        time.sleep(.1)
                    if key in world.get('branch_dies', []):
                        os.kill(os.getpid(), signal.SIGKILL)
                    if key in world.get('branch_fails', []):
                        raise RuntimeError('decreed branch failure')
                    return _orig(part, position, run_dir, task)
                setattr(branching_mod, fname, wrap_branch)
        if world.get('closure_fails') or world.get('closure_tamper'):
            orig_closure = worker_mod._closure_batch

            def hacked_closure(folder, task):
                if world.get('closure_fails'):
                    raise RuntimeError('decreed closure failure')
                items = orig_closure(folder, task)
                mode = world.get('closure_tamper')
                if mode == 'summary' and items:
                    items[0]['summary'] = dict(items[0]['summary'], ending='timeout')
                elif mode == 'omit' and items:
                    items = items[:-1]
                elif mode == 'empty' and items:
                    tname = next(iter(items[0]['tasks']))
                    items[0]['tasks'][tname] = dict(empty=dict(
                        family=items[0]['summary']['job']['family'], match=items[0]['summary']['match'],
                        seed=items[0]['summary']['job']['seed'], split=task['split'],
                        source=items[0]['summary']['source']))
                elif mode == 'symlink' and items:
                    for task_item in items[0]['tasks'].values():
                        if 'file' in task_item:
                            p = folder/'shards'/task_item['file']
                            real = p.with_name('real-' + p.name)
                            p.rename(real)
                            p.symlink_to(real)
                            break
                elif mode == 'shard_row' and items:
                    from open_parallel import ledger as op_ledger
                    from training.loop import archive as loop_archive, data as loop_data, shards as loop_shards
                    from training.loop.protocol import digest as loop_digest
                    tname = 'value' if 'value' in items[0]['tasks'] and 'file' in items[0]['tasks']['value'] else None
                    if tname is not None:
                        titem = items[0]['tasks'][tname]
                        old_p = folder/'shards'/titem['file']
                        shard = loop_archive.read(old_p)
                        shard['rows'][0]['x'][0] = 0.123456 if shard['rows'][0]['x'][0] != 0.123456 else 0.654321
                        new_key = loop_digest(shard)
                        new_rel = f'{tname}/{new_key}.json.gz'
                        new_p = folder/'shards'/new_rel
                        loop_archive.write(new_p, shard)
                        old_p.unlink()
                        new_stats = loop_data.validate(shard, for_fit=False)
                        new_chunk = dict(titem['chunk'], key=new_key, groups=loop_shards._groups(shard),
                                         stats=new_stats, audits=shard['audits'])
                        items[0]['tasks'][tname] = dict(chunk=new_chunk, stats=new_stats, file=new_rel,
                                                        desc=op_ledger.describe(new_p))
                elif mode == 'replace_file' and items:
                    from open_parallel import ledger as op_ledger
                    from training.loop import archive as loop_archive
                    tname = 'value' if 'value' in items[0]['tasks'] and 'file' in items[0]['tasks']['value'] else None
                    if tname is not None:
                        titem = items[0]['tasks'][tname]
                        p = folder/'shards'/titem['file']
                        shard = loop_archive.read(p)
                        shard['rows'][0]['x'][0] = 0.123456 if shard['rows'][0]['x'][0] != 0.123456 else 0.654321
                        p.unlink()
                        loop_archive.write(p, shard)
                        items[0]['tasks'][tname] = dict(titem, desc=op_ledger.describe(p))
                elif mode == 'chunk_stats' and items:
                    tname = 'value' if 'value' in items[0]['tasks'] and 'chunk' in items[0]['tasks']['value'] else None
                    if tname is not None:
                        items[0]['tasks'][tname]['chunk']['stats']['samples'] += 99
                return items
            worker_mod._closure_batch = hacked_closure
        if world.get('inspect_fails') or world.get('inspect_tamper'):
            orig_inspect = worker_mod._inspect_batch

            def hacked_inspect(folder, task):
                if world.get('inspect_fails'):
                    raise RuntimeError('decreed inspect failure')
                items = orig_inspect(folder, task)
                mode = world.get('inspect_tamper')
                if mode == 'omit' and items:
                    items = items[:-1]
                elif mode == 'bad_artifact' and items:
                    items[0]['artifact'] = '0' * 64
                elif mode == 'forged_row' and items:
                    for it in items:
                        it['row'] = dict(position=it['position'], state='played', trajectory='f'*64,
                                         forks_replayed=True, natural=False, ending='timeout',
                                         sides=dict(subject=dict(target='unresolved'), opponent=dict(target='unresolved')),
                                         probes=[], failures=[])
                        it['forks_proof_trusted'] = True
                return items
            worker_mod._inspect_batch = hacked_inspect
        return cli.main(args, launch=[sys.executable, '-B', str(HERE), path, 'parallel', 'worker'])
    producer = source.Source(world.get('producer', source.OWN))
    if command == 'bench':
        plan, engine, profile, output, *rest = args
        branch_parallel = '--branch-parallel' in rest
        games = int(rest[rest.index('--games')+1]) if '--games' in rest else (1 if branch_parallel else 2)
        workers = int(rest[rest.index('--workers')+1]) if '--workers' in rest else 2
        arms = {k: [sys.executable, '-B', str(HERE), path, k] for k in ('original', 'parallel')}
        found = cli.package().bench.run(producer, plan, engine=engine, profile=profile, output=output,
                                        games=games, workers=workers, branch_parallel=branch_parallel,
                                        limits=['--worker-gib', '.15', '--reserve-gib', '.05', '--disk-gib', '.2'],
                                        original=[*arms['original'], '--plan-tool'], launch=arms['parallel'])
        cli.emit(found)
        return 0 if found['status'] == 'PASS' else 1
    if args[0] == '--plan-tool':
        return producer.pilot.main(args[1:]) or 0
    return producer.tool.main(args) or 0


if __name__ == '__main__':
    sys.exit(main())

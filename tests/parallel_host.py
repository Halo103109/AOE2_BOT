"""The real parallel and original commands in a process of their own, in the world where only the clock runs.

    python tests/parallel_host.py WORLD.json parallel|original|bench ARGUMENTS...

The world file decrees results by opening and delays, failures or deaths by game, so that a test can say
which worker finishes first. A game is named SEED-MIRROR. One that waits goes on when its file exists.
dies_after_links kills the coordinator while it publishes. Only simulator, sheet folder and engine check are
replaced. Scheduling, recording, checking, publishing and proving are the real code.
"""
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


def decree(world, producer):
    """Install the world into the modules of whichever producer was loaded."""
    from sim.session import Session
    from training.loop import archive, engines, proof
    still = by_path('still_engine', HERE.with_name('still_engine.py'))
    if world.get('sheets'):
        producer.sheets.FOLDER = Path(world['sheets'])
    engines.checkout = lambda *_: None

    def step(self, orders=None, *, ticks=None):
        seed, late = self._world.seed, self._world.limit/self._world.hz
        if seed in world.get('timeout', []):
            return still._step(late, 'timeout', ())(self, orders, ticks=ticks)
        return still._step(18, 'win', (1+(seed+1) % 2,))(self, orders, ticks=ticks)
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
    if world.get('cpus') is not None:
        sys.modules['open_parallel.guard'].cpus = lambda c=world['cpus']: c
    if world.get('memory_bytes') is not None:
        sys.modules['open_parallel.guard'].memory = lambda m=world['memory_bytes']: m
    if world.get('disk_bytes') is not None:
        sys.modules['open_parallel.coordinator']._disk_free = lambda *_, d=world['disk_bytes']: d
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
        return cli.main(args, launch=[sys.executable, '-B', str(HERE), path, 'parallel', 'worker'])
    producer = source.Source(world.get('producer', source.OWN))
    if command == 'bench':
        plan, engine, profile, output = args
        arms = {k: [sys.executable, '-B', str(HERE), path, k] for k in ('original', 'parallel')}
        found = cli.package().bench.run(producer, plan, engine=engine, profile=profile, output=output, games=2,
                                        limits=['--worker-gib', '.15', '--reserve-gib', '.05', '--disk-gib', '.2'],
                                        original=[*arms['original'], '--plan-tool'], launch=arms['parallel'])
        cli.emit(found)
        return 0 if found['status'] == 'PASS' else 1
    if args[0] == '--plan-tool':
        return producer.pilot.main(args[1:]) or 0
    return producer.tool.main(args) or 0


if __name__ == '__main__':
    sys.exit(main())

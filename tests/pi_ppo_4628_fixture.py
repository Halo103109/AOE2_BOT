"""Compare public sim/ source snapshots in separate processes. No Git admission or model access."""
import json
from pathlib import Path
import subprocess
import sys

from pi_match import contract
from pi_ppo_4628 import probe, registration as reg
from tools import loop_reference, loop_siege_course as course
from training.loop import engines, pool
from training.loop.protocol import digest, require
from training.open_data import sheet
from training.referee_data import schema


def inspect(path, old):
    loop_reference.use_engine(path)
    engines.running(schema.PIN_V4 if old else reg.PIN)
    require(pool.build_id() == (schema.V4.sources if old else reg.SOURCES), 'unexpected source build')
    from sim.rules import Rules
    rules = Rules.load().export()
    book = course.book(course.load(sheet.FOLDER/'siege-course-v4.json'))
    # Reproduce only the public fixture. Real runs read the exact original ordered files.
    book['economy'].pop('gather_access')
    require(dict(rules=digest(rules), book=digest(book)) == reg.PROFILE
            and contract.ordered_profile(rules, book) == reg.ORDERED, 'wrong explicit fixture profile')
    entries = pool.builtin()
    opts = contract.target()['settings']
    for name in ('base', 'rule'):
        entries[name]['controller'].update({k: opts[k] for k in ('tactics', 'scope', 'reserve', 'siege')})
    return probe.fixture(pool.Pool(entries), rules, book)


def main():
    if sys.argv[1] == 'worker':
        print(json.dumps(inspect(Path(sys.argv[3]), sys.argv[2] == 'old')))
        return
    results = []
    for tag, path in zip(('old', 'new'), sys.argv[1:], strict=True):
        args = [sys.executable, '-B', '-m', 'tests.pi_ppo_4628_fixture', 'worker', tag, path]
        results.append(json.loads(subprocess.check_output(args)))
    for result in results:
        print(digest(result), [(name, s['seat'], s['choices'], s['suggested'],
                                sum(e['accepted'] for e in s['execution']),
                                sum(len(e['lines']) for e in s['execution'])) for name, seats in result['cases'].items() for s in seats])
    require(digest(results[0]) == digest(results[1]) == reg.CONTROL, 'public control changed')


if __name__ == '__main__':
    main()

"""Directory ownership and interrupted immutable publications shared by G readers."""
from collections.abc import Mapping
from pathlib import Path
import stat
import sys

from pi_match.runtime import _safe_path
from pi_parallel.store import TEMP
from pi_ppo_4628.bridge import output
from training.loop import engines
from training.loop.protocol import require

RUN, FROZEN = 'g-run.json.gz', 'g-frozen.json.gz'
SCHEDULE, INDEX = 'g-schedule.json.gz', 'g-index.json.gz'


def roots(inputs):
    if isinstance(inputs, Mapping):
        inputs = inputs.values()
    if isinstance(inputs, (str, Path)):
        inputs = (inputs,)
    return tuple(_safe_path(p) for p in inputs)


def destination(path, marker, *inputs, create=False):
    # Reach the actual imported checkout, even if the caller omitted it from
    # the declared paths. Offline readers need no SIM installation.
    if 'sim.session' in sys.modules:
        inputs = (*inputs, engines.package().parent)
    return output(Path(path), *(Path(p) for p in inputs), create=create, resume=marker)


def files(root, *, directories=()):
    """Inspect just this level. After link(2) a temp and final may share one inode."""
    names, twins = set(), {}
    for path in _safe_path(root).iterdir():
        info = path.lstat()
        if path.name in directories:
            require(stat.S_ISDIR(info.st_mode), 'unsafe G directory')
            continue
        require(stat.S_ISREG(info.st_mode) and info.st_nlink <= 2, 'unsafe G archive entry')
        if info.st_nlink == 2:
            twins.setdefault((info.st_dev, info.st_ino), []).append(path.name)
        if not TEMP.fullmatch(path.name):
            names.add(path.name)
    for pair in twins.values():
        require(len(pair) == 2 and any(TEMP.fullmatch(n) for n in pair)
                and any(n.endswith('.json.gz') for n in pair), 'foreign G archive link')
    return names

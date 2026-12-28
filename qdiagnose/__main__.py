"""Diagnose a pinned, completed qprefix result from stdin on CPU. No fit, writes or recovery."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import zlib

from qprefix.plan import RESEARCH
from training.loop.protocol import encode, require, sealed

if sys.platform == 'linux':
    from training.open_parallel import guard


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m qdiagnose', description=__doc__, allow_abbrev=False)
    parser.add_argument('--store', type=Path, required=True, help='existing rolling store')
    for pin in ('snapshot', 'audit', 'report', 'model'):
        parser.add_argument('--'+pin, required=True, help='externally retained '+pin+' sha256')
    args = parser.parse_args(argv)
    try:
        require(sys.platform == 'linux', 'verified rolling reads require Linux')
        from rolling.store import Store
        from .reader import diagnose

        if __name__ == '__main__':
            os.environ.update(dict.fromkeys(guard.THREADS, '1'))
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
        prior = json.load(sys.stdin)
        with Store(args.store).open() as store:
            result = diagnose(store, prior, snapshot=args.snapshot, audit=args.audit,
                              report=args.report, model=args.model)
        sys.stdout.buffer.write(encode(sealed(result))+b'\n')
        return 0
    except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, RuntimeError,
            AttributeError, ImportError, OverflowError, MemoryError, zlib.error) as exc:
        paused = isinstance(exc, MemoryError) or (sys.platform == 'linux' and isinstance(exc, guard.Paused))
        print(json.dumps(dict(status='PAUSED' if paused else 'BLOCKED', new_updates=0,
                              reason=f'{type(exc).__name__}: {exc}', **RESEARCH)), file=sys.stderr)
        return 75 if paused else 3


if __name__ == '__main__':
    sys.exit(main())

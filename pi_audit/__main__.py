"""Inspect the fixed, completed pi_parallel publication. No game, replay, fitting or output files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zlib

from pi_match.runtime import _models, _safe_path
from training.loop import predict
from training.loop.protocol import encode, require, sealed

from . import diagnose, verified


def execute(out, result):
    root = _safe_path(out)
    publication = verified.publication(root)
    if result != '-':
        require(not _safe_path(result).is_relative_to(root), 'model and publication must be separate')
    import torch

    torch.set_num_threads(1)
    require(str(torch.__version__) == publication[1]['binding']['torch'] and torch.get_num_threads() == 1,
            'need the original Torch build with one CPU thread')
    actors = {name: predict.Frozen(spec) for name, spec in _models(result).items()}
    return diagnose.audit(root, publication, actors)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m pi_audit', description=__doc__, allow_abbrev=False)
    parser.add_argument('--out', required=True, type=Path, help='existing pi_parallel publication directory')
    parser.add_argument('--result', required=True, help='approved adaptation JSON, or - for stdin')
    args = parser.parse_args(argv)
    try:
        report = execute(args.out, args.result)
        sys.stdout.buffer.write(encode(sealed(report))+b'\n')
    except (ValueError, OSError, ImportError, KeyError, IndexError, TypeError, EOFError,
            RuntimeError, OverflowError, AttributeError, zlib.error) as exc:
        # Do not emit local paths, raw inputs or a partial report.
        reason = str(exc) if type(exc) is ValueError else type(exc).__name__
        print(json.dumps(dict(status='BLOCKED', reason=reason[:180])), file=sys.stderr)
        return 3
    return 0


if __name__ == '__main__':
    sys.exit(main())

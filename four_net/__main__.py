"""Explicit, separate stages. Only sample, fit, audit and evaluate can publish research artifacts."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from pi_match.runtime import _safe_path
from pi_parallel.runner import Budget, Limits
from pi_parallel.store import _locked
from pi_ppo import __main__ as producer
from pi_ppo_4628.bridge import output
from training.loop.protocol import digest, encode, require, sealed
from training.open_parallel import guard

from . import collect, opponents, plan, runtime, standard
from .rechecks import GameBudget


def standard_command(args):
    action = args.action.removeprefix('standard-')
    config = plan.read(_safe_path(args.config))
    paths = plan.read(_safe_path(args.inputs)) if args.inputs else {}
    require(isinstance(paths, dict) and all(isinstance(v, str) and v for v in paths.values()),
            'invalid standard paths')
    paths = {k: _safe_path(Path(v)) for k, v in paths.items()}
    settings = dict(device=args.device, batch=args.batch, workers=args.workers)
    if action in ('inspect', 'check', 'bind'):
        return standard.check(config, paths, inspect=action == 'inspect', **settings)
    require(sys.platform == 'linux', 'Linux required')
    cap = args.max_new_games
    args.accounting = GameBudget(cap, args.max_replay_games).report()
    require(bool(args.replay_report) == bool(args.replay_pin), 'independent replay report and pin required')
    ex = standard.load(config, paths, **settings)
    if isinstance(ex, dict):
        return ex
    require(digest(ex.p) == args.manifest, 'standard manifest identity mismatch')
    args.accounting.update(manifest_sha256=args.manifest, domain=standard.SCOPE, promotion=False)
    create = action == 'sample' and bool(cap)
    inputs = [args.inputs, args.config, *paths.values()]
    prior = None
    if args.replay_report:
        inputs.append(_safe_path(args.replay_report))
        prior = plan.read(inputs[-1])
    root = output(args.out, *inputs, create=create)
    if not root.exists() and action == 'sample':
        raise guard.Paused('new-game-budget-reached')
    with _locked(root, 'output-busy'):
        budget = Budget(root, Limits(workers=args.workers))
        budget.room(start=True)
        producer._prepare(root, ex.p, create)
        result = ex.execute(action, root/'round', budget, None, max_new_games=cap,
                            max_replay_games=args.max_replay_games, replay_report=prior,
                            replay_pin=args.replay_pin, accounting=args.accounting)
        return dict(result, **plan.FLAGS, domain=standard.SCOPE, promotion=False, manifest_sha256=args.manifest)


def execute(args):
    if args.action.startswith('standard-'):
        return standard_command(args)
    p = plan.protocol(plan.read(args.config))
    if args.action == 'plan':
        return dict(status='PLAN_ONLY', manifest=p, plan=digest(p))
    require(sys.platform == 'linux', 'Linux required')
    if args.action == 'fixture':
        Budget(plan.ROOT, Limits(workers=args.workers)).room(start=True)
        return runtime.fixture(p, args.engine, workers=args.workers, negative=args.negative_load)
    paths = {k: _safe_path(Path(v)) for k, v in plan.read(args.inputs).items()}
    if args.action == 'inspect':
        from tools import loop_reference
        from training.loop import engines
        engines.checkout(paths['engine'], p['simulator'])
        loop_reference.use_engine(paths['engine'])
        engines.running(p['simulator'])
        identities = {name: opponents.identity(p, name, paths['game' if name == 'official' else 'library'])
                      for name in p['scripts']}
        return dict(status='INSPECTED_ONLY', identities=identities, plan=digest(p),
                    bindings={k: digest(v) for k, v in identities.items()})
    ex = runtime.bind(p, paths, pi_only=args.pi_only_research)
    pin = digest(ex.p)
    if args.action == 'bind':
        return dict(status='BOUND', manifest=ex.p, manifest_sha256=pin)
    require(pin == args.manifest, 'manifest identity mismatch')
    limits = Limits(workers=p['workers'])
    if args.action == 'probe':
        Budget(plan.ROOT, limits).room(start=True)
        return ex.diagnostic()
    create = args.action == 'sample'
    root = output(args.out, args.inputs, args.config, *paths.values(), create=create)
    with _locked(root, 'output-busy'):
        budget = Budget(root, limits)
        budget.room(start=True)
        producer._prepare(root, ex.p, create)
        # The shared output guard reserves roots containing schedule.json.gz for studies.
        return ex.execute(args.action, root/'round', budget, args.candidate)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('check', 'inspect', 'bind', 'sample', 'fit', 'audit', 'verify'):
        cmd = commands.add_parser('standard-'+name, allow_abbrev=False)
        cmd.add_argument('--config', type=Path, default=standard.DEFAULT)
        cmd.add_argument('--inputs', type=Path, required=name not in ('check', 'inspect'))
        cmd.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
        cmd.add_argument('--batch', type=int, default=128)
        cmd.add_argument('--workers', type=int, default=1)
        if name in ('sample', 'fit', 'audit', 'verify'):
            cmd.add_argument('--manifest', required=True)
            cmd.add_argument('--out', type=Path, required=True)
            cmd.set_defaults(max_new_games=None)
            cmd.add_argument('--max-replay-games', type=int, default=0)
            cmd.add_argument('--replay-report', type=Path)
            cmd.add_argument('--replay-pin')
            if name in ('sample', 'audit'):
                cmd.add_argument('--max-new-games', type=int, default=0)
    for name in ('plan', 'fixture', 'inspect', 'bind', 'probe', 'sample', 'fit', 'audit', 'evaluate', 'verify'):
        cmd = commands.add_parser(name, allow_abbrev=False)
        if name == 'fixture':
            cmd.add_argument('--engine', type=Path, required=True)
            cmd.add_argument('--workers', type=int, choices=(1, 2), default=1)
            cmd.add_argument('--negative-load', action='store_true')
            cmd.set_defaults(config=plan.DEFAULT)
            continue
        cmd.set_defaults(pi_only_research=False)
        if name in ('bind', 'probe', 'sample', 'fit', 'audit', 'verify'):
            cmd.add_argument('--pi-only-research', action='store_true')
        cmd.add_argument('--config', type=Path, default=plan.DEFAULT)
        if name != 'plan':
            cmd.add_argument('--inputs', type=Path, required=True)
        if name not in ('plan', 'inspect', 'bind'):
            cmd.add_argument('--manifest', required=True)
            if name != 'probe':
                cmd.add_argument('--out', type=Path, required=True)
                cmd.set_defaults(candidate=None)
                if name == 'evaluate':
                    cmd.add_argument('--candidate', required=True)
    args = parser.parse_args(argv)
    try:
        result = execute(args)
    except collect.Failed as exc:
        result = dict(**plan.FLAGS, status='BLOCKED', reason='failed-duel', **exc.details)
    except collect.BudgetReached as exc:
        result = dict(**plan.FLAGS, status='BLOCKED', reason=exc.why, **exc.details)
    except guard.Paused as exc:
        result = dict(**plan.FLAGS, status='BLOCKED', reason=exc.why)
    except (Exception, KeyboardInterrupt) as exc:
        # Do not print arbitrary parser errors, package text, model inputs or private paths.
        reason = str(exc)[:180] if type(exc) is ValueError else type(exc).__name__
        if args.action.startswith('standard-') and any(char in reason for char in ('/', '\\', '\n')):
            reason = 'invalid standard input or output path'
        result = dict(**plan.FLAGS, status='BLOCKED', reason=reason)
        if isinstance(exc, KeyError):
            result['reason'] = 'missing or invalid input field'
    result.update(getattr(args, 'accounting', {}))
    print(encode(sealed(result)).decode())
    return {'BLOCKED': 3, 'held': 4}.get(result['status'], 0)


if __name__ == '__main__':
    sys.exit(main())

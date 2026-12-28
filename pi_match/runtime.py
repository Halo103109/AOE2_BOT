"""One archived job per invocation. No controller code, fitting, forks or study registration."""
from __future__ import annotations

from pathlib import Path
import sys

from training.loop import archive, engines, games, pool, predict, proof
from training.loop.protocol import digest, require, unseal
from training.referee_data import schema
from tools import loop_reference

from . import contract, metrics


def _safe_path(path):
    """Refuse links, including dangling links, before opening an archive path."""
    path = Path(path).absolute()
    require(path == path.resolve() and not path.is_symlink(), 'redirected diagnostic path')
    if path.is_file():
        require(path.stat().st_nlink == 1, 'linked diagnostic file')
    return path


def _fixture():
    # These seeded, untrained actors are deliberately isolated from accepted().
    # The clone phase only exercises the native checkpoint binding on public QA.
    from training.loop.rich import Structured
    return {name: Structured(8, [], seed=seed).export(contract.REFERENCE, phases=['clone'])
            for name, seed in (('warm', 23), ('cold', 71))}


def _models(path):
    if str(path) == '-':
        return contract.accepted(sys.stdin.buffer)
    path = _safe_path(path)
    require(path.is_file() and path.stat().st_size == contract.SIZE, 'expected original adaptation JSON')
    with path.open('rb') as file:
        return contract.accepted(file)


class Diagnostic:
    def __init__(self, plan, engine, profile, result=None):
        import torch

        torch.set_num_threads(1)
        fixtures = result is None
        expected = contract.registration(smoke=plan['smoke'], fixtures=fixtures)
        require(digest(plan) == digest(expected), 'altered plan or wrong model source')
        self.plan = plan
        models = _fixture() if fixtures else _models(result)
        engines.checkout(engine, schema.PIN_V4)
        loop_reference.use_engine(engine)
        study = loop_reference.build(contract.target(), profile)
        require(study.id == plan['study'] and study.reference == plan['reference']
                and study.engine == plan['engine'] and pool.build_id() == schema.V4.sources,
                'another study, reference or producer')
        require(contract.ordered_profile(study.rules, study.book) == plan['ordered_profile'],
                'unexpected public profile key order')
        self.pool = study.pool(extra=models)
        entries = self.pool.entries
        base = entries['base']
        self.models = {k: digest(v) for k, v in models.items()}
        require(len(set(self.models.values())) == 2, 'identical models')
        for name, key in self.models.items():
            require(entries[name]['strategy'] == base['strategy'] and
                    entries[name]['controller'] == dict(base['controller'], kind='network', sha256=key),
                    'unmatched base or authority')
        self.settings = dict(book=study.book, rules=study.rules, tasks=[], source='diagnostic',
                             period=plan['settings']['period'], economy_s=plan['settings']['economy_s'])
        if not fixtures:
            require(self.pool.identity == contract.POOL and digest(self.settings) == contract.OPTIONS
                    and self.models == contract.MODELS, 'other controllers, models or rules')
        self.binding = dict(schema='ab.pi-match.binding.v1', **contract.FLAGS, plan=digest(plan),
                            actors='untrained-fixtures' if fixtures else 'accepted-clone-pair',
                            acceptance=None if fixtures else contract.SEAL,
                            smoke=plan['smoke'], models=self.models, pool=self.pool.identity,
                            settings=digest(self.settings), torch=str(torch.__version__),
                            device='cpu', threads=torch.get_num_threads())

    def preview(self):
        """Exercise both real inference paths without visiting the registered opening."""
        views, decisions = {}, []
        for job in contract.registration(smoke=True)['jobs']:
            run, _ = games.setup(self.pool, job, **{k: v for k, v in self.settings.items()
                                                   if k in ('book', 'rules', 'period', 'source')})
            first = run.preview(job['seat'])
            key = digest([first[k] for k in ('x', 'mask', 'state', 'orders')])
            require(run.session.tick == 0 and views.setdefault(job['pair'], key) == key,
                    'different initial public view or menu')
            chosen = 0 if job['subject'] == 'base' else predict.policy_choice(first['outputs'], first['mask'])
            require(first['suggested'] == chosen, 'wrong policy preview')
            decisions.append(chosen)
        return dict(self.binding, preview_seed=contract.SMOKE_SEED, initial_views=len(views),
                    previews=len(decisions), ticks=0, suggestions=digest(decisions))

    def prepare(self, out, *, create):
        root = _safe_path(out)
        require(not {p.casefold() for p in root.parts}.intersection(('rl-loop', '.git')),
                'choose a separate output root')
        if create:
            root.mkdir(parents=True, exist_ok=True)
        marker = _safe_path(root/'pi-match.json.gz')
        if create and not marker.exists():
            require(not any(root.iterdir()), 'output must be empty or already bound to this diagnostic')
            archive.write(marker, self.binding)
        archive.read(marker, digest(self.binding))
        for name in ('schedule.json.gz', 'games', 'proofs'):
            _safe_path(root/name)
        return root

    def _position(self, root, position):
        require(type(position) is int and 1 <= position <= len(self.plan['jobs']), 'unregistered position')
        job = self.plan['jobs'][position-1]
        key = digest(dict(pool=self.pool.identity, job=job, options=self.settings))
        folder = _safe_path(root/'games'/key)
        for name in ('summary.json.gz', 'evidence.json.gz', 'recording.json.gz'):
            _safe_path(folder/name)
        return job, folder, _safe_path(root/'proofs'/f'{position}.json.gz')

    def _read(self, root, position):
        job, folder, receipt = self._position(root, position)
        summary = archive.read(folder/'summary.json.gz')
        require(summary['artifact'] == folder.name and digest(summary['job']) == digest(job)
                and summary['source'] == 'diagnostic' and not summary['probes']
                and not summary['diagnostics'], 'another job, branch or source')
        options, document = proof.evidence(root, self.pool, summary)
        require(digest(options) == self.binding['settings'] and not document['branches']
                and not document['probes'] and archive.read(folder/'recording.json.gz', summary['recording']) == {},
                'changed settings, forks or learning inputs')
        body = unseal(document['snapshot'])
        require(body['branch'] == summary['match'] and body['source'] == 'diagnostic'
                and all(not step['forced'] for step in body['tape']), 'not a natural parent run')
        behavior = self.models.get(job['subject'], 'base')
        row = metrics.measure(summary, document, behavior)
        row.update(position=position, match=summary['match'], evidence=summary['evidence'],
                   summary=digest(summary), snapshot=document['snapshot']['sha256'])
        expected = dict(summary=row['summary'], match=row['match'], snapshot=row['snapshot'],
                        ending=summary['ending'], frames=len(body['tape']), decisions=len(document['decisions']),
                        probes=0, forks=0, branches=False)
        return summary, dict(binding=digest(self.binding), replay=expected, row=row), receipt

    def one(self, root, position, *, replay_only=False):
        job, folder, receipt = self._position(root, position)
        cached = receipt.exists()
        created = not (folder/'summary.json.gz').exists()
        if not replay_only and not cached:
            # Existing archive handles atomic publication and idempotent restart.
            # select never runs a second position or publishes aggregate results.
            archive.collect(root, self.pool, self.plan['jobs'], select=[digest(job)], **self.settings)
        summary, record, receipt = self._read(root, position)
        if replay_only or cached:
            archive.read(receipt, digest(record))
        if replay_only or not cached:
            result = proof.prove(root, self.pool, summary, options=self.settings, branches=False)
            require(digest(result) == digest(record['replay']), 'parent proof does not match the archive')
            if not replay_only:
                archive.write(receipt, record)
        return dict(schema='ab.pi-match.parent.v1', **contract.FLAGS, plan=self.binding['plan'],
                    smoke=self.plan['smoke'], receipt=digest(record), played_now=created,
                    replayed_now=replay_only or not cached, **record)

    def report(self, root):
        # Verify every proof binding and recompute metrics from the actual archive.
        # A fresh physical replay is an explicit replay invocation, never implicit here.
        archive.read(root/'schedule.json.gz', digest(dict(
            jobs=self.plan['jobs'], pool=self.pool.identity, entries=self.pool.entries,
            engine=self.pool.engine, settings=self.settings)))
        missing = [i for i in range(1, 13) if not (root/'proofs'/f'{i}.json.gz').is_file()]
        require(not missing, f'missing parent proofs at positions {missing}')
        rows, matches, folders = [], set(), set()
        for position in range(1, len(self.plan['jobs'])+1):
            summary, record, receipt = self._read(root, position)
            archive.read(receipt, digest(record))
            require(summary['match'] not in matches, 'duplicate match')
            matches.add(summary['match'])
            folders.add(summary['artifact'])
            failures = sorted(p.name for p in (root/'games'/summary['artifact']).glob('failed-*.json.gz'))
            rows.append(dict(record['row'], receipt=digest(record), replay=record['replay'],
                             prior_failures=failures))
        require({p.name for p in (root/'games').iterdir()} == folders and
                {p.name for p in (root/'proofs').iterdir()} == {f'{i}.json.gz' for i in range(1, 13)},
                'unexpected game or proof')
        return dict(metrics.compare(self.plan, rows), binding=self.binding)

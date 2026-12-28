"""Verify a completed qprefix chain without entering any fit or recovery path."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from continuity import learning
from qprefix import evidence, research
from qprefix.plan import DEVICES, RESEARCH
from training.loop import data, pool
from training.loop.protocol import digest, fingerprint, require, unseal
from training.open_parallel import safeio

from . import measure


def _checkpoint(store, audit, receipt, train, stamps):
    """Read the replaceable state and every immutable epoch receipt. Never repair an orphan."""
    root = store.root/'qprefix'

    def read(name, expected=None):
        path = root/name
        stamps[path] = store.stamp(path)
        return store.load(path, expected)

    binding = dict(schema='ab.qprefix.fit.v1', audit=digest(audit), snapshot=audit['snapshot'],
                   plan=receipt['plan'], **RESEARCH)
    payload = read('checkpoint.json.gz')
    require(set(payload) == {'binding', 'state'} and digest(payload['binding']) == digest(binding),
            'different Q checkpoint binding')
    state = payload['state']
    history = receipt['checkpoints']
    expected = dict(plan=receipt['plan'], curve=receipt['curve'], counts=data.validate(train, for_fit=True),
                    epoch=receipt['epochs'], updates=receipt['updates'], finished=True, kl_stop=False,
                    prior=history[:-1])
    require(set(state) == {*expected, 'model', 'optimizer'}
            and digest({k: state[k] for k in expected}) == digest(expected)
            and digest(state['model']) == receipt['model'], 'different final Q state')
    names = {f'epoch-{i}.json.gz' for i in range(1, len(history)+1)}
    require(names == {n for n in safeio.children(root) if n.startswith('epoch-')},
            'missing or unexpected Q epoch receipt')
    state_id = digest(state)
    for i, key in enumerate(history, 1):
        record = read(f'epoch-{i}.json.gz', key)
        final = i == len(history)
        require(fingerprint(record['checkpoint']) and digest(record) == digest(dict(
            epoch=i, updates=state['curve'][i-1]['updates'], fit=digest(binding),
            checkpoint=state_id if final else record['checkpoint'], finished=final)),
            'invalid Q epoch receipt')
    return state, state_id


def _restore(state, train, part, device):
    from training.loop import learner, rich

    cfg = learning.settings(part, 'q', device=device)
    require(digest(learner.protocol(train, cfg, None)) == digest(state['plan']), 'other fit protocol or Torch')
    model = state['model']
    vocab = rich.vocabulary(train['rows'])
    require(set(model) == {'schema', 'features', 'layout', 'reference', 'width', 'phases', 'temperature',
                           'vocab', 'tensors'} and model['schema'] == rich.SCHEMA
            and model['reference'] == train['reference'] and model['width'] == cfg.width
            and model['phases'] == ['q'] and digest(model['temperature']) == digest(1.)
            and model['vocab'] == dict.fromkeys(rich.COMPONENTS, vocab), 'other Q model or training vocabulary')
    net = rich.StructuredScorer(model, device='cpu').net
    # Native moment shape, step and finiteness checks into a disposable mapping. No optimizer.
    learner._restore_optimizer(SimpleNamespace(state={}), learner._parts(net, 'q'),
                               state['optimizer'], state['updates'])
    return net


def _groups(part):
    """data.dataset drops the observations of refused and censored groups. Read the pinned originals."""
    require(part.split == 'train', 'only train menus')
    groups = []
    for parent in part.records:
        path = part.root/'games'/parent['artifact']/'recording.json.gz'
        groups.extend(part.read(path, parent['recording'])['q'])
    return groups


def diagnose(store, sealed_report, *, snapshot, audit, report, model):
    """Caller holds an existing rolling store lock. All four pins come from outside the store."""
    require(all(map(fingerprint, [snapshot, audit, report, model])), 'external sha256 pins required')
    prior = unseal(sealed_report, report)
    receipt = prior['fit']
    device = receipt['plan']['settings']['device']
    require(prior['snapshot'] == snapshot and prior['audit'] == audit and receipt['model'] == model
            and device in DEVICES, 'different external Q identity')
    checked, parts, datasets = evidence.inspect(store, snapshot, device=device)
    require(digest(checked) == audit, 'different Q audit')
    # Reproduce the existing receipt check; no model predictions, selection or tuning on dev.
    result = research.result(checked, datasets, receipt, prior['scores'], prior['previous_updates'])
    require(digest(result) == report, 'different completed Q report')
    train, part = datasets['train'], parts['train']
    require(train['split'] == 'train' and train['task'] == 'q'
            and digest(train) == receipt['plan']['data'], 'different Q training partition')
    stamps = {}
    state, state_id = _checkpoint(store, checked, receipt, train, stamps)
    net = _restore(state, train, part, device)
    fixed = measure.fixed(train, _groups(part), net, families=sorted({r['family'] for r in part.records}))
    verified = checked['partitions']['train']
    totals = verified['coverage']['total']
    actual = fixed['coverage']['total']
    require(all(actual['arms'][k] == totals[k] for k in ('legal', 'attempted', 'unresolved'))
            and actual['arms']['labelled'] == totals['labels']
            and actual['refusals'] == verified['refusals']
            and fixed['diagnostics']['informative_starts'] == verified['support']['contrasts']
            and fixed['diagnostics']['informative_families'] == verified['support']['contrast_families'],
            'diagnostics disagree with Q audit')
    for p in parts.values():
        p.inputs.check()
    require(all(store.stamp(path) == stamp for path, stamp in stamps.items()), 'checkpoint changed during read')
    store.room()
    return dict(schema='ab.qdiagnose.v1', status='RESEARCH_ONLY', code=pool._tree(Path(__file__).parent),
                snapshot=snapshot, audit=audit, report=report, study=checked['study'], model=model,
                dataset=receipt['plan']['data'], split='train', reference=train['reference'], engine=train['engine'],
                parents=verified['parents'], untriggered_parents=verified['untriggered_parents'],
                plan=receipt['plan'], checkpoint=prior['checkpoint'], state=state_id,
                weights='final-only', available_epochs=[state['epoch']], epoch_receipts=receipt['checkpoints'],
                pre_update_batch_log=state['curve'], evaluation_device='cpu', new_updates=0,
                **fixed, **RESEARCH)

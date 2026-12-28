"""Read the original artifacts through their own verifiers. Never call fit, resume or publish."""
from __future__ import annotations

import json
from pathlib import Path

from continuity.source import Prefix, equal, interface
from pi_match import contract as c
from training.loop import predict, representation, shards
from training.loop.protocol import digest, fingerprint, require, unseal
from training.open_parallel import safeio
from training.referee_data import schema

from .plan import FAMILIES


def reviewed(plan, home):
    dev = Prefix(home, 'evaluate', FAMILIES)
    dev.review(plan['prefixes']['evaluate'])
    expected = dict(schema='ab.continuity.prefix.v1', version='v4', role='evaluate', split='dev',
                    interface=interface(), simulator=plan['simulator'], code=schema.V4.sources,
                    **{k: plan[k] for k in ('engine', 'study', 'producer', 'reference', 'profile', 'families')})
    equal({k: dev.origin[k] for k in expected}, expected, 'open dev identity')
    equal(dev.frozen.plan, c.target(), 'reference settings')
    require(len(dev.records) == len(dev.jobs) == 4*FAMILIES, 'incomplete dev prefix')
    return dev


def _reader(path):
    info = safeio.info(path)
    require(info.st_nlink == 1, 'linked model or report')
    return safeio.reader(path, safeio.stamp(info))


def frozen(spec, phase, key):
    """A structured checkpoint contains three modules, possibly two random ones."""
    require(phase in ('clone', 'value', 'q') and digest(spec) == key
            and spec['schema'] == 'ab.loop.structured.v2' and spec['width'] == 64
            and spec['reference'] == c.REFERENCE and spec['phases'] == [phase]
            and spec['features'] == digest(spec['layout']) == representation.SCHEMA_ID
            and type(spec['temperature']) in (int, float) and (phase == 'value' or spec['temperature'] == 1),
            'wrong model, phase, reference or layout: '+phase)
    return predict.Frozen(spec)


def policy(path, pin):
    with _reader(path) as stream:
        models = c.accepted(stream)
    require((pin['file'], pin['report'], pin['model']) == (c.FILE, c.SEAL, c.MODELS['warm']),
            'policy acceptance changed')
    return frozen(models['warm'], 'clone', pin['model'])


def value(path, plan, dev):
    from value_adapt import archive

    pin = plan['pins']['v']
    report = archive.verify(path, pin['archive'], emit_report=True)
    require(digest(report) == pin['report'] and report['schema'] == 'ab.continuity.adapt.v2'
            and report['head'] == 'value' and report['formal_admission'] is False, 'wrong V report')
    inputs = report['inputs']
    equal({k: v['acceptance'] for k, v in inputs.items()}, plan['prefixes'], 'V approved partitions')
    equal(inputs['evaluate']['origin'], dev.origin, 'V dev prefix')
    arm = report['adapted']
    require(arm['fit']['phase'] == 'value' and arm['fit']['data'] == report['target_train']
            and arm['evaluation']['dataset'] == shards.dataset_id(dev.dataset('value'))
            and arm['evaluation']['model'] == pin['model']
            and arm['calibration']['temperature'] == arm['model']['temperature'], 'V score or scale mismatch')
    return frozen(arm['model'], 'value', pin['model']), arm['evaluation']['scores']['v']


def _checkpoint(store, result):
    """The native recovery helper may repair an absent receipt. Here absence is fatal."""
    from qprefix.plan import RESEARCH

    root, fit = store.root/'qprefix', result['fit']
    saved = store.load(root/'checkpoint.json.gz')
    binding = dict(schema='ab.qprefix.fit.v1', audit=result['audit'], snapshot=result['snapshot'],
                   plan=fit['plan'], **RESEARCH)
    equal(saved['binding'], binding, 'Q checkpoint binding')
    state = saved['state']
    require(state['finished'] is True and state['kl_stop'] is False and state['epoch'] == fit['epochs']
            and state['updates'] == fit['updates'] and state['prior'] == fit['checkpoints'][:-1]
            and digest(state['plan']) == digest(fit['plan']) and digest(state['curve']) == digest(fit['curve'])
            and digest(state['model']) == fit['model'], 'Q checkpoint differs from result')
    for epoch, key in enumerate(fit['checkpoints'], 1):
        receipt = store.load(root/f'epoch-{epoch}.json.gz', key)
        final = epoch == fit['epochs']
        require(fingerprint(receipt['checkpoint']), 'invalid Q receipt')
        equal(receipt, dict(epoch=epoch, fit=digest(binding), finished=final,
                            updates=fit['curve'][epoch-1]['updates'],
                            checkpoint=digest(state) if final else receipt['checkpoint']), 'Q epoch receipt')
    return state['model']


def action_value(root, path, plan, dev):
    from qprefix import evidence, research
    from rolling.store import Store

    pin = plan['pins']['q']
    with _reader(path) as stream:
        prior = unseal(json.load(stream), pin['report'])
    require(prior['schema'] == 'ab.qprefix.result.v2' and prior['fit']['model'] == pin['model']
            and prior['audit'] == pin['audit'] and prior['snapshot'] == pin['snapshot'], 'wrong Q report')
    # Device here describes the original fit. Verification and forward passes never start CUDA.
    device = prior['fit']['plan']['settings']['device']
    with Store(Path(root)).open() as store:
        audit, parts, datasets = evidence.inspect(store, pin['snapshot'], device=device)
        require(digest(audit) == pin['audit'] and audit['study'] == plan['study']
                and audit['selected']['dev'] == [FAMILIES, plan['prefixes']['evaluate']], 'wrong Q audit or dev')
        equal(parts['dev'].origin, dev.origin, 'Q dev origin')
        equal(parts['dev'].records, dev.records, 'Q parents and proofs')
        checked = research.result(audit, datasets, prior['fit'], prior['scores'], prior['previous_updates'])
        equal(checked, prior, 'Q recomputed dev scores')
        model = _checkpoint(store, checked)
        for part in parts.values():
            part.inputs.check()
    return frozen(model, 'q', pin['model']), checked

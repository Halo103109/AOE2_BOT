"""Portable, non-executable V archive. Verification never opens a study or fits a model."""
from __future__ import annotations

from dataclasses import asdict
import gzip
import json
from pathlib import Path

from continuity import learning
from continuity.source import ROLES, equal
from rolling import scoring
from training.loop import games, shards, study as schedules
from training.loop.protocol import OUTCOMES, digest, fingerprint, require, unseal
from training.open_data import migration, proofs, sheet
from training.open_parallel import safeio
from training.referee_data import schema

from . import paired
from .study import NAMES, check_curve, check_model, code, optimizer, randomness

SCHEMA = 'ab.value-adapt.archive.v1'


def build(study, states, baseline):
    results = {}
    for arm in paired.ARMS:
        results[arm] = learning._score('value', states[arm], study.dev, study.cal, baseline)
    rows = paired.predictions(results['warm']['model'], results['cold']['model'], study.dev)
    summary = paired.summarize(rows, {k: v['evaluation']['scores']['v'] for k, v in results.items()})
    # Each uncalibrated model is stored only once. Reconstruct the native
    # adapt.v2 score with the selected temperature and checkpoint on export.
    scores = {arm: {k: item[k] for k in ('evaluation', 'calibration', 'checkpoint')}
              for arm, item in results.items()}
    return dict(schema=SCHEMA, formal_admission=False, binding=study.binding, states=states,
                indices=study.indices, baseline=baseline, scores=scores, rows=rows, paired=summary)


def native(doc):
    binding = doc['binding']
    report = dict(schema='ab.continuity.adapt.v2', **{k: binding[k] for k in
                  ('formal_admission', 'head', 'device', 'inputs', 'pretraining', 'transfer', 'target_train')})
    for arm, name in NAMES.items():
        state, score = doc['states'][arm], doc['scores'][arm]
        report[name] = dict(score, fit=state['plan'], curve=state['curve'],
                            model=dict(state['model'], temperature=score['calibration']['temperature']))
    return report


def _indices(doc):
    """Bind each portable manifest to both the accepted prefix and the actual dataset."""
    binding = doc['binding']
    roles = dict(history='history_train', target='target_train', evaluate='dev', calibrate='calibration')
    require(set(doc['indices']) == set(roles), 'incomplete V indexes')
    public = {}
    for version, path, key in (('v2', sheet.DEFAULT, migration.SOURCE_ID),
                               ('v4', migration.TARGET, migration.TARGET_ID)):
        s = sheet.load(path)
        require(digest(s) == key, 'different public sheet')
        public[version] = s, schedules.assignments(migration.plans(s)[-1])
    seen = set()
    for role, name in roles.items():
        version, split = ROLES[role]
        s, openings = public[version]
        part, index = binding['inputs'][role], doc['indices'][role]
        origin, chunks = part['origin'], index['chunks']
        common = s['common']
        require(origin['sheet'] == digest(s) and origin['salt'] == s['formal']['salt']
                and origin['engine'] == schema.PROFILES[version].build, 'unregistered archive source')
        equal(origin['learner'], common['learner'], 'registered budget')
        equal(origin['profile'], common['profile'], 'registered profile')
        families = origin['families']
        equal(families, openings[split][:len(families)], 'registered opening prefix')
        equal(index['origin'], origin, 'index origin')
        require(digest(index) == binding[name] and index['schema'] == shards.SCHEMA
                and index['task'] == 'value' and index['split'] == split and not index['untriggered']
                and all(index[k] == origin[k] for k in ('reference', 'engine', 'salt'))
                and len(chunks) == 4*len(families), 'wrong '+role+' dataset')
        parents = []
        samples = censored = 0
        for i, chunk in enumerate(chunks):
            seed = families[i//4]
            require(chunk['seed'] == seed and chunk['family'] == games.family(seed)
                    and chunk['match'] not in seen and chunk['split'] == split and chunk['groups'] == 1
                    and chunk['proofs'] and set(chunk['proofs']) <= set(proofs.FOLDERS)
                    and all(fingerprint(v) for v in chunk['proofs'].values()), 'invalid archived parent')
            seen.add(chunk['match'])
            audit, = chunk['audits']
            require(all(audit[k] == chunk[k] for k in ('match', 'split', 'seed', 'family', 'source'))
                    and audit['receipt'] == chunk['snapshot'] and audit['source'] == 'sim'
                    and audit['target'] in OUTCOMES and type(audit['count']) is int
                    and audit['count'] == chunk['stats']['samples'] > 0, 'bad seat audit')
            samples += audit['count']
            censored += audit['target'] == 'unresolved'
            parents.append({k: v for k, v in chunk.items() if k not in ('key', 'source', 'stats', 'groups', 'audits')})
        require(index['results'] == digest(parents) and part['acceptance'] == digest(dict(origin, parents=parents)),
                'wrong '+role+' acceptance')
        expected = dict(families=len(families), attempted_families=len(families), untriggered=0,
                        episodes=len(chunks), samples=samples, source='sim', censored=censored)
        equal(binding['counts']['history' if role == 'history' else split], expected, role+' counts')

    # One audited subject per parent. Check both row order and the effective
    # weight used by shards.Rows, including unequal trajectory lengths.
    rows = doc['rows']
    chunks = doc['indices']['evaluate']['chunks']
    pos = 0
    for chunk in chunks:
        audit, = chunk['audits']
        n = audit['count']
        require(type(n) is int and n > 0 and pos+n <= len(rows)
                and audit['match'] == chunk['match'] and audit['family'] == chunk['family'],
                'invalid archived dev trajectory')
        for counter, row in enumerate(rows[pos:pos+n]):
            require(all(row[k] == audit[k] for k in ('match', 'seat', 'family', 'target'))
                    and row['id'] == digest([row['match'], row['seat'], row['tick'], counter])
                    and row['weight'] == len(rows)/(len(chunks)*n), 'wrong archived dev row')
        pos += n
    require(pos == len(rows), 'unexpected dev rows')


def _protocol(binding):
    from training.loop import learner
    require(binding['schema'] == 'ab.value-adapt.binding.v1' and binding['formal_admission'] is False
            and binding['head'] == 'value' and binding['device'] == 'cpu'
            and binding['optimizer'] == 'AdamW/foreach=False', 'bad V experiment')
    equal(binding['code'], code(), 'archive source code')
    inputs = binding['inputs']
    require(set(inputs) == set(ROLES) and all(fingerprint(binding[k]) for k in
            ('pretraining', 'history_train', 'target_train', 'dev', 'calibration')), 'bad input fingerprints')
    target = inputs['target']['origin']
    seen = set()
    for role, (version, split) in ROLES.items():
        part = inputs[role]
        origin = part['origin']
        require(fingerprint(part['acceptance']) and origin['role'] == role and origin['version'] == version
                and origin['split'] == split and origin['adapter'] == binding['code']['continuity'],
                'bad archive role')
        families = origin['families']
        require(len(families) >= origin['learner']['min_families'] and len(set(families)) == len(families)
                and seen.isdisjoint(families), 'bad family support or overlap')
        seen.update(families)
        counts = binding['counts']['history' if role == 'history' else split]
        if role == 'history':
            require(origin['reference'] != target['reference'], 'history reference reused')
            batch = origin['learner']['batch']
            steps = (counts['samples']+batch-1)//batch
            equal(binding['history_updates'], steps*origin['learner']['tasks']['value']['epochs'], 'history updates')
        else:
            for k in ('study', 'registration', 'engine', 'reference', 'salt', 'learner'):
                equal(origin[k], target[k], 'different '+k)
        require(counts['source'] == 'sim' and counts['families'] == len(families)
                and counts['samples'] >= counts['episodes'] == 4*len(families)
                and 0 <= counts['censored'] <= counts['episodes']*target['learner']['max_censored'],
                'bad '+split+' support')
    cfg = dict(target['learner'])
    cfg.update(cfg.pop('tasks')['value'], device='cpu')
    cfg = learner.Fit(**cfg)
    equal(binding['rng'], randomness(cfg), 'RNG schedule')
    transfer = binding['transfer']
    require(transfer['encoder'] == 'reference.encode.' and all(fingerprint(transfer[k]) for k in
            ('source', 'fresh', 'initial', 'source_vocab', 'target_vocab')), 'bad transfer')
    cold = dict(schema=learner.CHECKPOINT, data=binding['target_train'], phase='value', settings=asdict(cfg),
                torch=str(learner.torch.__version__), initial=None)
    equal(binding['plans'], dict(cold=cold, warm=dict(cold, initial=transfer['initial'])), 'archived arm plans')
    return cfg, target


def validate(doc):
    """Recheck optimizer, calibrated score identities and both CIs using the archive alone."""
    from training.loop import learner
    require(doc['schema'] == SCHEMA and doc['formal_admission'] is False
            and set(doc['states']) == set(doc['scores']) == set(paired.ARMS), 'invalid archive')
    binding = doc['binding']
    _indices(doc)
    cfg, target = _protocol(binding)
    counts = binding['counts']
    train_info = {k: target[k] for k in ('reference', 'salt', 'engine')}
    scoring.check_baseline(doc['baseline'], train_info, binding['target_train'])
    vocab = doc['states']['cold']['model']['vocab']
    fresh = learner.Structured(cfg.width, vocab, seed=cfg.seed).export(target['reference'])
    equal(digest(fresh), binding['transfer']['fresh'], 'fresh weights')
    equal(digest(vocab['reference']), binding['transfer']['target_vocab'], 'training vocabulary')
    report = native(doc)
    scores = {}
    for arm, name in NAMES.items():
        state, item = doc['states'][arm], report[name]
        equal(state['counts'], counts['train'], 'training support')
        equal(state['plan'], binding['plans'][arm], 'archive checkpoint plan')
        check_curve(state['curve'], counts['train']['samples'], cfg)
        require(type(state['epoch']) is type(state['updates']) is int
                and state['epoch'] == cfg.epochs and state['updates'] == state['curve'][-1]['updates']
                and state['finished'] is True and state['kl_stop'] is False, 'unfinished V checkpoint')
        model = state['model']
        check_model(model, fresh)
        optimizer(state)
        identity = dict(head='value', snapshot=digest(binding), model=digest(model), checkpoint=digest(state),
                        dev=binding['dev'], calibration=binding['calibration'], baseline=digest(doc['baseline']))
        scoring.validate(dict(snapshot=identity['snapshot'], formal_admission=False, score=item),
                         identity, state, counts['dev'], counts['calibration'])
        scores[arm] = item['evaluation']['scores']['v']
    summary = paired.summarize(doc['rows'], scores)
    require(summary['parents'] == counts['dev']['episodes'], 'dev episode count')
    equal(summary, doc['paired'], 'paired report')
    return report


def verify(path, expected, *, emit_report=False):
    path = Path(path)
    require(fingerprint(expected), 'independently retained archive sha256 required')
    info = safeio.info(path)
    require(info.st_nlink == 1, 'linked archive')
    with safeio.reader(path, safeio.stamp(info)) as stream, gzip.GzipFile(fileobj=stream) as gz:
        doc = unseal(json.load(gz), expected)
    report = validate(doc)
    if emit_report:
        return report
    return dict(status='VERIFIED', formal_admission=False, archive=expected, experiment=digest(doc['binding']),
                report=digest(report), pretraining=report['pretraining'], paired=doc['paired'],
                acceptance={k: v['acceptance'] for k, v in report['inputs'].items()},
                history_updates=doc['binding']['history_updates'],
                updates={k: v['updates'] for k, v in doc['states'].items()},
                new_updates=0, source_rechecked=False)

"""Read-only G. No actor, optimizer, command or reward channel is available here."""
from __future__ import annotations

from collections import Counter
from math import isclose

from training.loop import pool, predict
from training.loop.protocol import OUTCOMES, digest, fingerprint, require
from training.referee_data import replay, schema

from . import terminal


def policy(key):
    """The greedy checkpoint entry produced by opponents.participants on this reference."""
    from pi_match import contract
    settings = contract.target()['settings']
    return pool.entry('learned', 'checkpoint', pool.builtin()['base']['strategy'], sha256=key,
                      **{k: settings[k] for k in ('tactics', 'scope', 'reserve', 'siege')})


def controller(entry):
    config = entry['controller']
    require((entry['origin'], config['kind']) in (('checkpoint', 'network'), ('verified-script', 'external'))
            and fingerprint(config.get('sha256')) and not {'sample', 'stream', 'diagnostic', 'bottom'} & config.keys(),
            'G requires a frozen network or verified script, no proxy')
    return dict(type=config['kind'], version=replay.controller_version(config, entry['strategy']))


def preflight(spec, entries, jobs, *, pending_candidate=False):
    """Check the entire slate without constructing a world, a factory or a dummy frame."""
    vocab = spec['vocab']['own']
    known = dict(vocab)
    require(len(known) == len(vocab) and {'controller.type', 'controller.version'} <= known.keys(),
            'missing G controller vocabulary')
    missing, checks = [], {}
    for job in jobs:
        require(job['actors'] == [job['opponent'], 'candidate'] and job['seat'] == 2
                and job['against'] == 1 and job['subject'] == 'candidate', 'wrong G seat assignment')
        for seat, name in enumerate(job['actors'], 1):
            if name in checks:
                continue
            # Before restoring the audited candidate we already know its kind.
            identity = ({'type': 'network'} if pending_candidate and seat == 2
                        else controller(entries[name]))
            checks[name] = identity
            for field, value in identity.items():
                if value not in known['controller.'+field]:
                    missing.append(f'{seat}/{name}/controller.{field}')
    require(checks, 'empty G slate')
    require(not missing, 'G unsupported before dispatch: '+', '.join(missing))
    return checks


def registered(p, candidate=None):
    expected = {name: pool.entry(name, 'verified-script', sha256=key)
                for name, key in p['bindings'].items()}
    if p['stage'] == 'self':
        expected['history'] = policy(p['history_model'])
    if candidate is not None:
        expected['candidate'] = policy(candidate)
    return expected


def examples(doc, summary):
    """Use the V4 whitelist and native masks, keeping labels outside the encoder."""
    import numpy as np
    from training.referee_value import contract

    terminal.check(doc, summary)
    terminal.check_frames(doc, summary)
    final, frames = doc['terminal'], doc['global_frames']
    identities = frozenset([summary['job']['family'], *(final[k] for k in ('session', 'world', 'match', 'snapshot'))])
    manifest = contract.Manifest(digest(frames), dict(purpose='new-game-post-hoc'),
                                 schema.V4.names, schema.V4.channels, summary['job']['salt'], None,
                                 {final['match']: final}, identities, False)
    fields = contract.Fields()
    pairs = [contract.frame(manifest, f, fields) for f in frames]
    columns, meta = zip(*pairs, strict=True)
    arrays = {k: np.stack([x[k] for x in columns]) for k in ('values', 'mask', 'grid', 'grid_mask')}
    contract._check_relative(manifest.names, arrays['values'], arrays['mask'])
    # Scoring has no access to outcomes. Join the seat-1 label only after the forward.
    return contract.Examples(manifest, fields, **arrays, shared=[x['shared'] for x in columns],
                             own=[x['own'] for x in columns], meta=list(meta),
                             target=np.full(len(meta), -1, np.int64), coverage={})


def predict_frames(batch, spec, net, temperature):
    """Only supported observations enter a forward. Never replace an unknown controller."""
    from training.referee_value import evaluate, inputs

    require(len(batch) and all(r['split'] == 'test' for r in batch.meta)
            and bool((batch.target == -1).all()), 'G requires unlabeled new test frames')
    support, reasons = inputs.support(spec, batch, 'history')
    rows = [dict(tick=r['tick'], support=s, reasons=why, probs=None)
            for r, s, why in zip(batch.meta, support, reasons, strict=True)]
    ok = [s != inputs.REFUSED for s in support]
    probs = None
    if any(ok):
        from training.referee_value import model
        subset = batch.take(ok)
        encoded = inputs.encode(spec, subset, 'history')
        probs = evaluate.probabilities(model.logits(net, encoded, device='cpu'), temperature)
        for row, p in zip((r for r, use in zip(rows, ok) if use), probs.tolist(), strict=True):
            require(predict.valid_probabilities(p, 3), 'invalid new-game G output')
            row['probs'] = p
    return rows, support, probs


class Referee:
    def __init__(self, artifact, pin, calibration):
        require(digest(artifact) == pin['model'] and artifact['view'] == 'history'
                and artifact['architecture'] == 'shared' and artifact['binding']['synthetic'] is False
                and artifact['trained']['updates'] > 0 and artifact.get('calibration')
                and fingerprint(pin.get('report')) and fingerprint(artifact['calibration'].get('data'))
                and artifact['calibration']['temperature'] == artifact['temperature']
                and calibration.get('data') == artifact['calibration']['data']
                and artifact['spec']['names'] == list(schema.V4.names)
                and artifact['spec']['channels'] == list(schema.V4.channels), 'invalid G identity')
        from training.referee_value import model
        self.key, self.report = pin['model'], pin['report']
        self.net = model.restore(artifact).requires_grad_(False)
        self.spec, self.temperature = artifact['spec'], artifact['temperature']
        self.calibration = calibration
        self._inputs = self._identity()

    def _identity(self):
        return digest([self.key, self.report, self.spec, self.temperature, self.calibration,
                       {k: t.detach().cpu().tolist() for k, t in self.net.state_dict().items()}])

    def check_inputs(self):
        require(self._inputs == self._identity()
                and not self.net.training and not any(p.requires_grad for p in self.net.parameters()),
                'changed frozen G inputs')

    def score(self, doc, summary):
        from training.referee_value import evaluate, inputs

        self.check_inputs()
        if self.calibration['status'] == 'RESEARCH_ONLY':
            require(digest(summary['job']) in self.calibration['test_jobs']
                    and [x['controller'] for x in doc['terminal']['context']['players']]
                    == self.calibration['controllers'], 'outside frozen G study')
        batch = examples(doc, summary)
        rows, support, probs = predict_frames(batch, self.spec, self.net, self.temperature)
        losses = None
        label = summary['subject' if summary['job']['seat'] == 1 else 'opponent']['target']
        if probs is not None and label != 'unresolved':
            losses = {k: float(v.mean()) for k, v in
                      evaluate.losses(probs, [OUTCOMES.index(label)]*len(probs)).items()}
        return dict(status='POST_HOC_ONLY' if inputs.REFUSED not in support else 'BLOCKED', model=self.key, report=self.report,
                    calibration=self.calibration, match=summary['match'], split='test', seat=1, target=label,
                    frames=batch.manifest.id, terminal=digest(doc['terminal']), support=dict(Counter(support)),
                    rows=rows, losses=losses, reward=False)


def load(plan, args):
    """Read the same independently pinned journal as joint_review, including its calibration set."""
    from joint_review import referee
    from referee_trends import PLAN, audit, experiment, trial
    from training.referee_value import contract, evaluate, inputs, model
    from .plan import read

    approvals = {k: plan['prefixes'][v] for k, v in trial.ROLES.items()}
    tickets = []
    review = audit.review(args['study'], approvals, cache=args['g_cache'], retained=tickets)
    ready = trial.prepare(review, tickets)
    require(review['study'] == plan['study'] and ready['status'] == 'EVIDENCE_READY', 'G evidence held')
    pin = plan['pins']['g']
    artifact, report = referee._artifact(args['g_run'], pin, ready['source'])
    net = model.restore(artifact)
    t = artifact['calibration']
    identities = frozenset(x.match[k] for x in tickets for k in (*contract.UNIQUE, 'family', 'opening'))
    for split in ('calibration', 'dev'):
        whole = experiment._load(split, review, tickets, identities)
        support, _ = inputs.support(artifact['spec'], whole, 'history')
        part = whole.take([s != inputs.REFUSED and y >= 0 for s, y in zip(support, whole.target, strict=True)])
        require(contract.content_id(part) == report['data'][split], 'G partition drift')
        logits = model.logits(net, inputs.encode(artifact['spec'], part, 'history'), device='cpu')
        probs = evaluate.probabilities(logits, artifact['temperature'])
        if split == 'calibration':
            require(t['frames'] == len(part) and t['families'] == len({r['family'] for r in part.meta})
                    and t['temperature'] == artifact['temperature'], 'G calibration scope')
            for key, p in [('before', evaluate.probabilities(logits)), ('after', probs)]:
                loss = evaluate.losses(p, part.target)['log_loss']
                require(isclose(float(loss @ contract.weights(part.meta)), t[key], rel_tol=1.e-4, abs_tol=1.e-5),
                        'G calibration error differs from report')
        else:
            reliability = evaluate.reliability(probs, part.target, part.meta)
    for source in {x.inputs for x in tickets}:
        source.check()
    limit = read(PLAN)['max_ece']
    worst = max(x['ece'] for x in reliability.values())
    passed = (t['at_bound'] is False and .05 < t['temperature'] < 20 and worst <= limit
              and not any(w.endswith('/history') for w in report['scores']['warnings']))
    calibration = dict(status='PREFIX_ONLY' if passed else 'BLOCKED', dev_max_ece=worst, limit=limit,
                       data=t['data'], new_domain='BLOCKED')
    return Referee(artifact, pin, calibration)

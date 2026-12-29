"""Keep the immutable producer chain and the target GPU observations separate."""
from math import isclose, isfinite
from pathlib import Path

from pi_ppo import __main__ as producer, plan, update
from pi_ppo.cycle import Cycle, _policy_holds
from training.loop import archive, pool, rewards
from training.loop.protocol import digest, fingerprint, require, sealed


# pool._tree at 907202e. The only bridge change through 9842daf is output path protection.
ADAPTER = '04feb1c8dffc5ebc9184b002e5115254eede8dc39055cdf8006ee5250a29df44'
BRIDGE = 'de62de7580d6eb62a058f6a981e7d613d8e104c3cdd7d39e13efe1449ecdc2aa'
READER = 'e54086aeafebac0482c6598e2d9e9c28a1412dcf584ccea050ed0ee0ec9fca9d'
FLOATS = ('origin_kl', 'decision_kl', 'max_abs', 'mean_abs')
TOL = dict(abs_tol=1.e-6, rel_tol=1.e-5)


def target():
    """Read the current device used by .to('cuda'), never an archive or CLI label."""
    import torch
    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    require(props.name and props.major > 0, 'missing CUDA device identity')
    return dict(device='cuda', index=index, name=props.name, capability=[props.major, props.minor],
                uuid_sha256=digest(str(props.uuid)) if getattr(props, 'uuid', None) else None,
                torch=str(torch.__version__), cuda=torch.version.cuda)


def compare(saved, actual, result, cfg):
    """Both reports must independently support the same decision and the original curve."""
    for change in (saved, actual):
        require(set(change) == {'device', 'threshold', 'positions', 'changed', *FLOATS}
                and change['device'] == cfg.device == 'cuda' and change['threshold'] == plan.MIN_DELTA,
                'wrong policy change schema, device or threshold')
        n, count = change['positions'], change['changed']
        require(type(n) is int and type(count) is int and n > 0 and 0 <= count <= n,
                'invalid policy change counts')
        require(all(type(change[k]) is float and isfinite(change[k]) and change[k] >= 0 for k in FLOATS)
                and change['mean_abs'] <= change['max_abs'] <= 1
                and (count > 0) == (change['max_abs'] > plan.MIN_DELTA), 'invalid policy change values')
        kl = change['decision_kl']
        require(isclose(kl, result['curve'][-1]['decision_kl'], **TOL)
                and (kl > cfg.max_kl) is result['kl_stop'], 'checkpoint policy KL mismatch')
    for key in ('positions', 'changed'):
        require(saved[key] == actual[key], f'policy_change.{key} differs')
    for key in FLOATS:
        require(isclose(saved[key], actual[key], **TOL), f'policy_change.{key} outside tolerance')
    return {k: actual[k]-saved[k] for k in FLOATS if digest(actual[k]) != digest(saved[k])}


class Resume(Cycle):
    """Use the native loop, including its prior and prior_update links, across the boundary."""

    def __init__(self, root, study, warm, config, budget, *, history, review, receipt=None):
        require(config['adapter'] == ADAPTER and config['bridge'] == READER
                and config['schema'] == 'ab.pi-ppo.4628b3e.v1' and config['learner']['device'] == 'cuda',
                'unregistered producer or reader')
        require(type(history) is int and history > 0 and fingerprint(review), 'expected trusted history tip')
        original = dict(config, bridge=BRIDGE)
        producer._prepare(root, original, False)
        # The externally pinned review commits to fit -> sample -> previous review, recursively.
        archive.read(root/f'round-{history:06}/dev/review.json.gz', review)
        self.history, self.tip, self.expected = history, review, receipt
        self.path = root/'pi-ppo-resume.json.gz'
        require(self.path.exists() or not (root/f'round-{history+1:06}').exists(), 'missing compatibility receipt')
        self.proof = dict(schema='ab.pi-ppo-resume.v1', **plan.FLAGS, producer='907202e',
                          protocol=digest(original), reader=digest(config), verifier=pool._tree(Path(__file__).parent),
                          target=target(), tolerance=TOL, history=history, review=review, rounds=[])
        # New samples bind the independently verified receipt. Historical samples keep their protocol.
        self.successor = dict(config, compatibility=receipt)
        super().__init__(root, study, warm, original, budget)

    def _sample(self, c, *, create):
        return super()._sample(c, create=create and c.step > self.history)

    def _fit(self, c, ds, stats, *, create):
        if c.step > self.history:
            return super()._fit(c, ds, stats, create=create)
        # Native epoch, AdamW, dataset, prior_update, finite gradients and support checks.
        result, hold = update.fit(self, c, ds, stats, create=False)
        record = dict(**plan.FLAGS, round=c.step, sample=c.sample, behavior=c.behavior, hold=hold,
                      before=update.parameters(c.initial), candidate=None, checkpoint=None,
                      status='held', reward=rewards.REWARD)
        c.recheck = None
        if result:
            cfg = self._settings('ppo', c.step)
            saved = archive.read(c.fit)['policy_change']
            actual = update.policy_change(c.initial, result, ds['rows'], cfg)
            delta = compare(saved, actual, result, cfg)
            hold.extend(_policy_holds(result, actual))
            record.update(candidate=digest(result['model']), checkpoint=digest(result),
                          after=update.parameters(result['model']), status='held' if hold else 'fitted',
                          updates=result['updates'], curve=result['curve'], plan=result['plan'], policy_change=saved)
            last = c.final.parent/f"saved-{result['epoch']:06}.json.gz"
            c.recheck = dict(saved=saved, actual=actual, delta=delta, kl_stop=result['kl_stop'],
                             epochs=digest(archive.read(last)))
        archive.read(c.fit, digest(record))
        return result, record

    def _review(self, c, result, fit, jobs, *, create):
        if c.step > self.history:
            return super()._review(c, result, fit, jobs, create=create)
        # Recompute the full original audit. Its only policy inputs (changed, kl_stop,
        # gradients) have already passed exact checks. Keep its original fit pointer.
        review = super()._review(c, result, fit, jobs, create=False)
        self.proof['rounds'].append(dict(round=c.step, prior=c.prior, sample=c.sample, fit=digest(fit),
                                         behavior=c.behavior, candidate=fit['candidate'], checkpoint=fit['checkpoint'],
                                         review=digest(review), recheck=c.recheck, fit_hold=fit['hold'],
                                         hold=review['hold'], decision=review['decision']))
        if c.step == self.history:
            require(digest(review) == self.tip and target() == self.proof['target'], 'history or device changed')
            key = digest(self.proof)
            require(self.expected is None or key == self.expected, 'incompatible target receipt')
            continuing = self.extend and not (result and review['hold'])
            if self.path.exists():
                archive.read(self.path, key)
            elif continuing:
                require(create, 'missing compatibility receipt')
                archive.write(self.path, self.proof)
            if continuing:
                # Only provenance changes. Schedules, optimizer settings and audit gates stay fixed.
                self.p = self.successor
        return review

    def execute(self, action, count):
        require(action in ('verify', 'run') and count >= self.history and not self.proof['rounds'],
                'expected a complete prefix')
        self.extend = count > self.history
        require((action == 'verify' and not self.extend and self.expected is None) or fingerprint(self.expected),
                'verify history first and pin its compatibility receipt')
        report = super().execute(action, count)
        require(len(self.proof['rounds']) == self.history, 'history continues after stop')
        return dict(report, compatibility=sealed(self.proof))

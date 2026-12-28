"""Apply one law to CPU draws, PPO objective (including entropy), ratios and KL."""
from dataclasses import dataclass
from math import isclose, isfinite, log
from statistics import fmean

from pi_ppo.plan import MIN_DELTA
from training.loop import actions, predict
from training.loop.protocol import require


@dataclass(frozen=True)
class ActorTemperature:
    """Picklable, per-instance forward hook on rich.Head, after its legal mask."""
    value: float

    def __post_init__(self):
        require(type(self.value) in (int, float) and isfinite(self.value) and self.value > 0,
                'invalid actor temperature')

    def __call__(self, head, inputs, output):
        require(head.name == 'actor', 'only scale the masked actor logits')
        return dict(output, logits=output['logits']/self.value)

    def attach(self, net):
        # Never modify the weights, scalar baseline, reference calibration,
        # global classes, or any model used for greedy evaluation.
        if self.value != 1.:
            net.actor.register_forward_hook(self)
        return net


def check_mask(mask):
    require(len(mask) == predict.N and all(type(ok) is bool for ok in mask) and mask[0]
            and not any(mask[len(actions.PRODUCTION):]), 'unexpected production mask')


def greedy_comparison(models, rows, budget):
    """Use the unscaled CPU audit actors on identical, already sampled inputs."""
    scorers = {name: predict.Frozen(spec) for name, spec in models.items()}
    families = set()
    positions = vs_warm = vs_control = both = 0
    for i, r in enumerate(rows):
        if i % 128 == 0:
            budget.room()
        mask = r['mask']
        check_mask(mask)
        if sum(mask) == 1:
            continue
        top = {name: predict.policy_choice(net.infer(r['x'], mask, state=r['state']), mask)
               for name, net in scorers.items()}
        positions += 1
        vs_warm += top['explore'] != top['warm']
        vs_control += top['explore'] != top['control']
        if top['explore'] not in (top['warm'], top['control']):
            both += 1
            families.add(r['family'])
    return dict(positions=positions, vs_warm=vs_warm, vs_control=vs_control,
                vs_both=both, changed_families=len(families))


def comparison(rows, origin, candidate, cfg, curve, stopped):
    """Compare the same controllable rows on the same device. Verify actual objective ratios."""
    before, origin_kl = origin
    after, kl = candidate
    require(isclose(kl, curve[-1]['decision_kl'], abs_tol=1.e-6, rel_tol=1.e-5)
            and (kl > cfg.max_kl) == stopped, 'checkpoint policy KL mismatch')
    deltas, ratios, errors = [], [], []
    flips = 0
    for r, left, right in zip(rows, before, after, strict=True):
        key, p, ratio = left
        other, q, new = right
        mask = r['mask']
        check_mask(mask)
        a = r['action']
        require(key == other == r['id'] and type(a) is int and 0 <= a < len(mask) and mask[a],
                'mismatched PPO decision')
        for distribution in (r['distribution'], p, q):
            predict.policy_choice(dict(pi=distribution), mask)
        old = r['probability']
        require(old == r['distribution'][a] > 0 and isfinite(ratio) and ratio > 0
                and abs(log(ratio)) <= 1.e-4 and isfinite(new) and new >= 0
                and isclose(p[a], old*ratio, abs_tol=1.e-6, rel_tol=1.e-5)
                and isclose(q[a], old*new, abs_tol=1.e-6, rel_tol=1.e-5), 'incorrect PPO ratio')
        errors.append(abs(ratio-1))
        if sum(mask) > 1:
            ratios.append(new)
            deltas.append(max(abs(x-y) for x, y in zip(p, q, strict=True)))
            flips += p.index(max(p)) != q.index(max(q))
    require(deltas, 'no controllable action')
    return dict(device=cfg.device, threshold=MIN_DELTA, positions=len(deltas),
                changed=sum(d > MIN_DELTA for d in deltas), max_abs=max(deltas), mean_abs=fmean(deltas),
                top_changes=flips, origin_kl=origin_kl, decision_kl=kl, max_origin_ratio_error=max(errors),
                final_ratio=dict(min=min(ratios), max=max(ratios), mean=fmean(ratios),
                                 outside_clip=sum(abs(r-1) > cfg.clip for r in ratios)))


def score(spec, rows, cfg, temperature, *, origin):
    """Run the native weighted decision KL and observe the exact Categorical used by objective."""
    from training.loop import learner
    torch = learner.torch
    net = ActorTemperature(temperature).attach(learner.Structured.restore(spec)).to(cfg.device).eval()
    decisions = []

    class Observer:
        def outputs(self, batch, phase):
            result = net.outputs(batch, phase)
            z = result['logits']
            mask = torch.tensor([r['mask'] for r in batch], device=cfg.device, dtype=torch.bool)
            require(z.device.type == result['critic'].device.type == cfg.device and z.shape == mask.shape
                    and bool(torch.isfinite(z[mask]).all() and torch.isneginf(z[~mask]).all()
                             and torch.isfinite(result['critic']).all()), 'wrong device, logits or critic')
            old = torch.tensor([r['probability'] for r in batch], device=cfg.device, dtype=torch.float32)
            actions = torch.tensor([r['action'] for r in batch], device=cfg.device, dtype=torch.long)
            ratio = torch.distributions.Categorical(logits=z).log_prob(actions).exp()/old
            if origin:
                # Categorical normalizes via logsumexp, whereas _ppo_check
                # uses log_softmax. Check both before the first optimizer step.
                require(bool((ratio.log().abs() <= 1.e-4).all()), 'incorrect origin PPO ratio')
            decisions.extend((r['id'], p, v) for r, p, v in
                             zip(batch, z.softmax(-1).tolist(), ratio.tolist(), strict=True))
            return result

    kl = learner._ppo_check(Observer(), rows, cfg.device, cfg.batch, origin=origin)
    return decisions, kl

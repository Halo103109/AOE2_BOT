"""Independent held-out comparison of wider MLPs for the native range queue."""
import numpy as np

if __name__ != '__main__' or 'quality' not in globals():
    from training.net_data import generate, label, load_kernel
    from training.net_rank import _keys, _fresh, sets, fingerprint, quality, promote

SEED_W = 660601
WIDE_N = 16384
BOUNDARY = 16384


def study(raw):
    """Block all prior inputs before sampling. Never mine the evaluation rows."""
    kernel = load_kernel(raw)
    prior = sets(raw)
    old, _ = generate(raw)
    x0, y0 = prior['train']
    used = np.unique(_keys(np.vstack([old] + [x for x, _ in prior.values()])))
    rng = np.random.default_rng(SEED_W)
    def batch(n, focused):
        nonlocal used
        x = _fresh(rng, used, n, focused)
        used = np.concatenate((used, _keys(x)))
        return x
    general, focused = batch(WIDE_N, False), batch(WIDE_N, True)
    def holdout(lo, hi):
        x = np.vstack((general[lo:hi], focused[lo:hi]))
        return x, label(kernel, x)
    # Train only on extra observations close to the two range scores crossing.
    # Filter this *separate* draw, never a validation or test row.
    pool = batch(64000, False)
    y = label(kernel, pool)
    hard = np.flatnonzero(np.abs(y[:, 2] - y[:, 3]) <= 800)[:BOUNDARY]
    if len(hard) != BOUNDARY:
        raise ValueError('insufficient boundary samples')
    return dict(train=(np.vstack((x0, pool[hard])), np.vstack((y0, y[hard]))),
                valid=holdout(0, WIDE_N // 2), test=holdout(WIDE_N // 2, WIDE_N),
                old_test=prior['old_test'], prior_test=prior['test'],
                probes=prior['probes'])


def allow_wide(before, after):
    """A trial needs both independent improvement and limited prior regressions."""
    return (promote(before, after)
            and after['test']['full'] <= before['test']['full']
            and after['prior_test']['objective'] <= before['prior_test']['objective'] + 1
            and after['old_test']['range_pair'] <= before['old_test']['range_pair'] + 1)


def select_wide(value, parent, step, trial):
    """Use only the fixed validation set, including for the range constraint."""
    ok = (value['range_pair'] <= parent['range_pair']
          and value['full'] <= parent['full'] and value['subsets'] <= parent['subsets'])
    return (not ok, value['objective'], value['range_pair'], -value['exact'], step, trial)

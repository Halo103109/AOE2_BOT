"""The public v2 budget. No private path, simulator or optimizer is needed here."""
from pathlib import Path

from training.loop import contrast, pool, study
from training.loop.protocol import digest, require
from training.open_data import migration, sheet

SPLITS = ('train', 'dev')
DEVICES = ('cpu', 'cuda')
RESEARCH = dict(formal_admission=False, deployment=False, exploratory=True)
PARENTS = 4  # castle-push, two known opponents, both mirrors


def frozen():
    s = sheet.load(migration.TARGET)
    require(digest(s) == migration.TARGET_ID, 'wrong open-study-v2 sheet')
    return s


def budget(s, *, device='cpu'):
    require(device in DEVICES, 'unsupported Q device')
    cfg = dict(s['common']['learner'])
    cfg.update(cfg.pop('tasks')['q'])
    return dict(schema='ab.qprefix.budget.v1', sheet=digest(s), head='q',
                learner=dict(cfg, device=device), initialization='cold', threads=1,
                controls=['base', 'rule', 'suggested'], tie=contrast.TIE,
                bootstrap=dict(unit='opening-family', seed=17, draws=s['common']['gate']['draws'],
                               percentiles=[.025, .975]),
                proof_parents={k: PARENTS*n for k, n in s['formal']['fork_proof_families'].items()},
                code=pool._tree(Path(__file__).parent), **RESEARCH)


def review_window(s):
    # All full variants share exactly the same opening assignment.
    assigned = study.assignments(sheet.formal(s, s['matrix']['cells'][0]['name'], sheet.FULL))
    first = 8
    stop = s['formal']['fork_proof_families']['train']
    return first, stop, assigned


def proposal(*, device='cpu'):
    """The next *one* review point, not an instruction to collect until a gate passes."""
    s = frozen()
    fixed = budget(s, device=device)
    first, stop, assigned = review_window(s)
    return dict(schema='ab.qprefix.proposal.v1', status='PLAN_ONLY', budget=fixed,
                train=dict(positions=[PARENTS*first+1, PARENTS*stop], seeds=assigned['train'][first:stop],
                           max_new_parents=PARENTS*(stop-first), review_after=PARENTS*stop),
                dev=dict(parents=PARENTS*8, seeds=assigned['dev'][:8]),
                **RESEARCH)

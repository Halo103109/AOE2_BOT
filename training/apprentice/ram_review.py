"""Offline validation-group review: did a siege ram fire, keep trying, or withdraw first?

Pure function over battle.play's trace and report; no teacher, simulator or IO. Fire comes only
from report["outcome"]["fired"]: no damage is not read as no fire, nor is pathing or safety inferred.
"""
TARGETS = frozenset(("attack_building", "attack_production", "attack_defense"))
# Same melee interception threshold as doctrine.advise for topic "siege".
INTERCEPT_CT = 300
BUCKETS = ("fired", "assault_and_withdraw", "assault_no_fire", "withdraw_no_assault",
           "target_no_assault", "no_target")


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _count(value, name):
    _need(type(value) is int and value >= 0, f"{name} must be a non-negative int")
    return value


def diagnose(trace, report):
    """Return one flat dict per episode. Accepts in-memory tuples or JSON lists."""
    _need(isinstance(trace, (list, tuple)) and trace, "trace must be a non-empty sequence")
    _need(isinstance(report, dict), "report must be a dict")
    decisions, outcome = report.get("decisions"), report.get("outcome")
    _need(isinstance(decisions, (list, tuple)) and len(decisions) == len(trace),
          "report decisions must be a sequence as long as the trace")
    _need(isinstance(outcome, dict), "report outcome must be a dict")
    fired = _count(outcome.get("fired"), "outcome fired")
    issued = _count(report.get("issued"), "report issued")
    end = _count(report.get("tick"), "report tick")
    stats = dict.fromkeys(("target_steps", "assault_steps", "assault_orders", "withdraw_steps",
                           "intercept_steps", "withdraw_after_assault"), 0)
    group, last, orders = None, -1, 0
    for i, (row, step) in enumerate(zip(trace, decisions)):
        _need(isinstance(row, dict), f"trace row {i} must be a dict")
        _need(row.get("topic") == "siege", f"trace row {i} is not topic siege")
        _need(isinstance(row.get("group"), str) and row["group"], f"trace row {i} lacks a group")
        _need(group in (None, row["group"]), f"trace row {i} mixes groups")
        group = row["group"]
        legal, x = row.get("legal"), row.get("x")
        _need(isinstance(legal, (list, tuple)) and legal and all(type(k) is str for k in legal)
              and len(set(legal)) == len(legal), f"trace row {i} has an invalid menu")
        _need(isinstance(x, dict), f"trace row {i} lacks features")
        melee = _count(x.get("enemy_melee_threat_dist_ct"), f"row {i} melee distance")
        _need(isinstance(step, (list, tuple)) and len(step) == 3, f"decision {i} is malformed")
        tick, action, issued_now = step
        _need(_count(tick, f"decision {i} tick") > last, f"decision {i} is out of time order")
        last = tick
        _need(type(action) is str and action in legal, f"decision {i} is not on its menu")
        _need(type(issued_now) is bool, f"decision {i} issued flag must be a bool")
        _need(not (issued_now and action == "keep"), f"decision {i} issued an order for keep")
        orders += issued_now
        stats["target_steps"] += bool(TARGETS.intersection(legal))
        stats["intercept_steps"] += melee < INTERCEPT_CT
        if action in TARGETS:
            stats["assault_steps"] += 1
            stats["assault_orders"] += issued_now
        elif action == "withdraw":
            stats["withdraw_steps"] += 1
            stats["withdraw_after_assault"] += stats["assault_steps"] > 0
    _need(orders == issued, "issued flags do not add up to report issued")
    _need(end >= last, "report tick precedes the last decision")
    attacked, withdrew = stats["assault_steps"] > 0, stats["withdraw_steps"] > 0
    bucket = ("fired" if fired else "assault_and_withdraw" if attacked and withdrew else
              "assault_no_fire" if attacked else "withdraw_no_assault" if withdrew else
              "target_no_assault" if stats["target_steps"] else "no_target")
    return dict(group=group, steps=len(trace), fired=fired, issued=issued, **stats, bucket=bucket)

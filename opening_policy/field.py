"""Public ground targets and task continuity for a single policy seat."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import dist, isfinite

from tools.task_model import PlanCandidate, UnitOrderSpec

from .menu import MAX_ACTORS, Intent, check, field_workers


@dataclass(frozen=True)
class Terrain:
    """The trusted observer supplies discovered ground and approved waypoints only."""
    buildable: frozenset = frozenset()
    explore: tuple = ()
    rally: tuple = ()
    recovery: frozenset = frozenset()

    def __post_init__(self):
        check(type(self.buildable) is type(self.recovery) is frozenset, "mutable terrain")
        points = self.explore + self.rally
        check(type(self.explore) is type(self.rally) is tuple and len(points) <= 8
              and all(type(p) is tuple and len(p) == 2 and
                      all(type(v) in (float, int) and isfinite(v) and v >= 0 for v in p)
                      for p in (*points, *self.recovery)) and len(set(points)) == len(points),
              "invalid waypoints")


@dataclass(frozen=True)
class Task:
    """Never expose grant details or another policy's unverified goal to a scorer."""
    grant: object
    action: Intent
    site: int = 0
    lost: bool = False
    site_identity: tuple = ()
    detour: Intent | None = None
    resource_point: tuple | None = None


def _observed(view):
    contacts = []
    visible = {e.id for e in view.visible}
    forgotten = tuple(e for e in view.memory if e.id not in visible)
    for e in (*view.visible, *forgotten):
        if e.owner == view.owner or e.owner in view.allies or not 0 <= view.tick - e.tick <= 45 * view.hz:
            continue
        contacts.append((e.id, e.kind, tuple(e.pos), e.hp, e.tick, e.id in visible))
    return tuple(sorted(set(contacts)))


def _route_open(origin, point, contacts, types, view):
    """A conservative straight-line check, not a guarantee of path safety."""
    dx, dy = point[0] - origin[0], point[1] - origin[1]
    for _, name, pos, _, tick, visible in contacts:
        if not visible and view.tick - tick >= 5 * view.hz:
            continue
        spec = types.get(name)
        if spec is None:
            return False
        if spec.attack:
            t = ((pos[0] - origin[0]) * dx + (pos[1] - origin[1]) * dy) / (dx*dx + dy*dy or 1)
            t = min(1., max(0., t))
            if dist(pos, (origin[0] + t*dx, origin[1] + t*dy)) <= spec.reach + 1:
                return False
    return True


def _recovery(task, worker, own, view, contacts, types, terrain):
    """Only interrupted, cost-free actions can resume. Never send build twice."""
    a = task.action
    if task.lost or a.verb in ("train", "wait", "research"):
        return task, None
    if a.verb in ("build", "finish"):
        site_id = task.site or a.target
        if not site_id:
            if worker.order.verb != "finish":
                return task, None
            site_id = worker.order.target
        site = own.get(site_id)
        if (not site or site.finished or
                (task.site_identity and task.site_identity != (site.kind, site.pos)) or
                (a.verb == "build" and (site.kind != a.item or site.pos != a.point))):
            return replace(task, lost=True), None
        task = replace(task, site=site_id, site_identity=(site.kind, site.pos))
        point = site.pos
        a = Intent("construction", a.actor, "finish", target=site_id)
    elif a.verb == "gather":
        points = [pos for i, name, pos, n, medium, _ in view.resources
                  if i == a.target and n > 0 and medium == "land"
                  and (not a.resource or name == a.resource)
                  and (task.resource_point is None or pos == task.resource_point)
                  and not any(u.resource_id == i for u in view.own)]
        if len(points) != 1:
            return replace(task, lost=True), None
        point = points[0]
    elif a.verb == "move":
        if a.point not in terrain.explore + terrain.rally and a.point not in terrain.recovery:
            return task, None
        point = a.point
    elif a.verb == "assault":
        # Pursuit already involves danger. Require actual current contact on resume.
        return task, a if any(p == a.point and seen and hp > 0
                              for _, _, p, hp, _, seen in contacts) else None
    else:
        return task, None
    return task, a if _route_open(worker.pos, point, contacts, types, view) else None


def _diversions(task, unit, view, contacts, types, terrain):
    """Offer a cost-free substitute in the current domain. Never nest a second one."""
    original = task.action
    if task.lost or task.detour is not None:
        return
    if original.domain == "scouting" and original.verb == "move" and original.resource == "explore":
        for point in terrain.rally:
            if (point != original.point and dist(unit.pos, point) > .5
                    and _route_open(unit.pos, point, contacts, types, view)):
                yield Intent("scouting", unit.id, "move", point=point, resource="withdraw")
    elif original.domain == "tactics" and original.verb == "assault":
        bases = [(b.pos, types[b.kind].sight) for b in view.own
                 if b.kind == "town_center" and b.hp > 0 and b.finished and not b.inside]
        threats = {p for _, name, p, hp, _, current in contacts
                   if current and hp > 0 and name in types and types[name].attack
                   and p != original.point and any(dist(p, base) <= r for base, r in bases)}
        for point in sorted(threats, key=lambda p: (dist(p, unit.pos), p))[:2]:
            yield Intent("tactics", unit.id, "assault", point=point, resource="defend")
    elif original.domain == "economy" and original.verb == "gather":
        fields = {u.resource_id for u in view.own if u.resource_id}
        best = {}
        for uid, resource, point, amount, medium, _ in view.resources:
            if (medium != "land" or amount <= 0 or uid in fields or uid == original.target
                    or resource == original.resource or resource not in types[unit.kind].gathers
                    or not _route_open(unit.pos, point, contacts, types, view)):
                continue
            rank = (dist(unit.pos, point), uid)
            if resource not in best or rank < best[resource]:
                best[resource] = rank
        for resource, (_, uid) in sorted(best.items()):
            yield Intent("economy", unit.id, "gather", target=uid, resource=resource)


def _squads(singles, own, known):
    """Offer local alternatives using only independently legal member choices.

    Issuing a new plan groups adjacent units in 8-tile cells. Later operations
    follow the original common goal, even if the members have moved apart.
    One member appears at most once per size and identical operation.
    """
    bins = {}
    for a in singles:
        if a.domain == "lifecycle":
            t = known[a.actor]
            if t.action.domain not in ("scouting", "tactics"):
                continue
            anchor = (t.grant.goal, t.grant.phase, t.action.verb, t.action.point,
                      t.detour.point if t.detour else None)
        else:
            anchor = tuple(int(x // 8) for x in own[a.actor].pos)
        key = (a.domain, a.verb, a.point, a.resource, anchor)
        bins.setdefault(key, []).append(a)
    for group in bins.values():
        if len(group) < 2:
            continue
        group.sort(key=lambda a: (own[a.actor].pos, own[a.actor].kind, a.actor))
        sizes = {n for n in (2, 4, MAX_ACTORS) if n <= len(group)}
        if len(group) <= MAX_ACTORS:
            sizes.add(len(group))
        for size in sorted(sizes):
            for i in range(0, len(group) - size + 1, size):
                members = tuple(a.actor for a in group[i+1:i+size])
                yield replace(group[i], members=members)


def field_menu(menu, frame, rules, terrain, tasks, *, ttl=0, diversions=False):
    """Attach visible military moves and changes to the exact previously owned grant."""
    view = frame.view
    own = {u.id: u for u in view.own}
    types, _, _, supplies, *_ = rules.profile(view.civ, view.techs)
    farmers = field_workers(view, supplies)
    contacts = _observed(view)
    active = {k for k, v in frame.modes.items() if v == "policy"}
    known, recovery, status, extra = {}, {}, [], []
    # WHOLE-01 closes expired grants before giving us the frame. A closed actor is
    # already touched at this barrier and cannot be claimed again until the next.
    cooling = set(tasks) - set(frame.grants)
    for actor, task in tasks.items():
        u, g = own.get(actor), frame.grants.get(actor)
        if (actor in farmers or not u or not u.finished or u.inside or not g or g != task.grant or
                g.actor != actor or g.lease.seat != view.owner or g.lease.match_id != menu.match or
                g.generation != menu.generation or g.expires <= menu.tick or
                g.phase not in ("active", "paused") or g.domain not in active):
            continue
        task, resume = _recovery(task, u, own, view, contacts, types, terrain)
        known[actor] = task
        status.append((actor, task.action.domain, task.action.verb, task.action.item,
                       g.phase, g.expires, task.site, task.lost, resume is not None))
        if diversions:
            a, b = task.action, task.detour
            detail = (b.resource, b.target, b.point) if b else ("", 0, None)
            status[-1] += (a.resource, a.target, a.point, *detail)
        if "lifecycle" not in active:
            continue
        options = ["continue_current", "yield_to_base"]
        if not task.lost and 0 < g.expires - menu.tick <= ttl // 2:
            options.append("renew")
        if g.phase == "paused":
            if resume is not None:
                restore = Intent("lifecycle", actor, "resume")
                extra.append(restore)
                recovery[restore] = resume
            if diversions:
                for target in _diversions(task, u, view, contacts, types, terrain):
                    alternative = Intent("lifecycle", actor, "resume", target=target.target,
                                         point=target.point, resource=target.resource)
                    extra.append(alternative)
                    recovery[alternative] = target
        elif (g.phase == "active" and (not task.lost or task.detour is not None) and
              task.action.verb in ("build", "finish", "gather", "move", "assault")
              and (task.action.verb != "build" or task.site)):
            options.append("interrupt_pause")
        for operation in options:
            extra.append(Intent("lifecycle", actor, operation,
                                resource=task.detour.resource if task.detour else ""))
    for u in own.values():
        spec = types[u.kind]
        if (u.id in frame.grants or u.id in cooling or u.inside or not u.finished
                or spec.footprint or spec.medium != "land" or spec.gathers
                or not spec.attack or not spec.speed):
            continue
        if "scouting" in active:
            for point in terrain.explore + terrain.rally:
                if dist(u.pos, point) > .5:
                    purpose = "withdraw" if point in terrain.rally else "explore"
                    extra.append(Intent("scouting", u.id, "move", point=point, resource=purpose))
        if "tactics" in active:
            if u.order.verb != "guard":
                extra.append(Intent("tactics", u.id, "guard"))
            positions = sorted({p for _, _, p, *_ in contacts}, key=lambda p: (dist(u.pos, p), p))
            for point in positions[:4]:
                extra.append(Intent("tactics", u.id, "assault", point=point))
    extra += list(_squads(extra, own, known))
    catalog = tuple(sorted([a for a in menu.catalog if a.actor not in cooling] + extra,
                           key=lambda a: a.ordering))
    check(len(catalog) == len({a.key for a in catalog}), "ambiguous field action")
    state = replace(menu.state, tasks=tuple(sorted(status)), contacts=contacts)
    return replace(menu, state=state, catalog=catalog), known, recovery


def change(frame, action, known, recovery, *, ttl):
    task = known[action.actor]
    grant = task.grant
    check(frame.grants.get(action.actor) == grant, "stale capability")
    plan = None
    if action.verb == "resume":
        check(action in recovery, "unapproved destination")
        a = recovery[action]
        if action.diversion:
            check(a.verb in ("move", "gather", "assault") and task.detour is None
                  and (a.target, a.point, a.resource) == (action.target, action.point, action.resource),
                  "invalid diversion")
        check(a.verb in ("finish", "gather", "move", "assault") and a.domain == grant.domain,
              "unsafe or paid resume")
        order = UnitOrderSpec(a.actor, a.verb, a.target, a.point, a.item)
        plan = PlanCandidate(grant.goal, (order,))
    return frame.change(grant, action.verb, candidate=plan,
                        ttl=ttl if action.verb == "renew" else None)


def verify_change(record, request, action, task, resume, previous_verb):
    """Confirm the grant transition and any resulting physical command separately."""
    from .audit import Outcome, _validate_receipt
    op, actor = action.verb, action.actor
    before = task.grant
    after = record.grants.get(actor)
    events = [e for e in record.events if e.actor == actor and e.request == request]
    check(len(events) == 1 and events[0].reason == op and request.prior == before,
          "missing lifecycle event")
    replies = [r for r in record.replies if r.command.order.actor == actor]
    if op == "yield_to_base":
        check(after is None and all(r.command.source == "rule" for r in replies)
              and events[0].grant.lease.directive_kind == "revoke", "still controlled")
        return Outcome(action, "released", "no-command")
    check(after and events[0].grant == after and after.actor == actor and
          after.lease.lease_id == before.lease.lease_id and after.goal == before.goal and
          after.lease.match_id == record.beat.match_id and after.lease.seat == record.seat and
          after.generation == before.generation == record.beat.generation and
          after.unit_generation == before.unit_generation and after.domain == before.domain and
          after.expires >= record.beat.tick + record.ticks, "grant mismatch")
    if op == "renew":
        check(after.expires == record.beat.tick + request.ttl > before.expires
              and after.lease.grant_seq > before.lease.grant_seq and after.phase == before.phase
              and after.target == before.target and all(r.command.source == "rule" and
              r.command.order.verb == "unload" and before.domain in ("production", "upgrade")
              for r in replies), "unexpected renewal")
        return Outcome(action, "renewed", "no-command")
    check(after.expires == before.expires, "unexpected deadline change")
    if op == "continue_current":
        check(before == after and all(r.command.source == "rule" and
              r.command.order.verb == "unload" and before.domain in ("production", "upgrade")
              for r in replies), "continue changed command")
        return Outcome(action, "continued", "no-command")
    pause = op == "interrupt_pause"
    check(op in ("resume", "interrupt_pause") and
          after.lease.grant_seq > before.lease.grant_seq and
          after.phase == ("paused" if pause else "active"), "phase mismatch")
    expected = resume
    if pause:
        check(before.target == after.target, "discarded target")
        verb = "guard" if before.domain in ("scouting", "tactics") else "idle"
        if previous_verb in ("idle", verb):
            check(not replies, "redundant hold")
            return Outcome(action, "paused", "no-command")
        expected = Intent(before.domain, actor, verb)
    check(expected is not None and len(replies) == 1, "missing transition command")
    _validate_receipt(record, after, replies[0], expected, pause=pause)
    check(replies[0].accepted, "transition not executed")
    return Outcome(action, "paused" if pause else "diverted" if action.diversion else "resumed", "free")

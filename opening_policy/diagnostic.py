"""One fixed 27-second diagnostic pair. No registry, development or formal model inputs."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from training.loop.protocol import digest, require

from .archive import DiagnosticRegistration
from .integration import inspect_host
from .memory import Recurrent
from .network import ActorCritic
from .ordinary import preview
from .small_batch import Controls, Entry, _config
from .treasury import DIRECT, FARM_MIXED


class ShortEntry(Entry):
    @property
    def config(self):
        return dict(super().config, limit_s=27)


@dataclass(frozen=True)
class Diagnostic:
    """Distinct type and identity. Never construct, truncate or alter a FirstBatch."""
    build: str
    before: str
    train: tuple[ShortEntry, ...]
    controls: Controls

    @property
    def digest(self):
        return digest(("native-diagnostic-only-1", asdict(self)))

    def bind_training(self, index, driver, *, expected):
        require(expected == self.digest and type(index) is int and index in (0, 1),
                "wrong diagnostic slot")
        reg = self.train[index].slot.bind(driver, build=self.build, model=self.before,
                                          plan=self.digest)
        return DiagnosticRegistration(**vars(reg))


def fixed():
    installed = inspect_host()
    require(not installed.blockers, "incompatible diagnostic installation")
    model = Recurrent.attach(ActorCritic.initial(seed=17), seed=28)
    controls = Controls(ttl=24, save_ticks=180, diversions=True, survey=True, temperature=1.)
    build = digest(("native-diagnostic-only-1", asdict(installed)))
    modes = {1: {k: "policy" for k in (*DIRECT, "lifecycle")}}
    rows = []
    for reverse in (False, True):
        config = dict(_config("rush", 36), limit_s=27)
        slot = preview(config, seed=17, stream=93, seat=1, build=build, modes=modes,
                       reverse=reverse, exclusive=FARM_MIXED, greedy=False, **asdict(controls))
        rows.append(ShortEntry("rush", 36, 17, slot))
    return Diagnostic(build, model.version, tuple(rows), controls), model


def check_plan(batch, row, model, *, expected):
    reference, actor = fixed()
    require(type(batch) is Diagnostic and reference == batch and reference.digest == expected
            and type(row) is ShortEntry and row in reference.train
            and type(model) is Recurrent and model.export() == actor.export(),
            "only the fixed diagnostic pair is allowed")


def check_ticket(driver, ticket, *, build, expected):
    batch, _ = fixed()
    index = int(ticket.fixture.reverse)
    require(build == batch.build and expected == ticket.key
            and ticket == batch.bind_training(index, driver, expected=batch.digest)
            and driver.game._session._spec["seed"] == 17 and ticket.conditions.horizon == 54,
            "foreign diagnostic ticket")


def capture(session, turns, events):
    """After close only. Use the same referee export as the settlement, never a second read."""
    seats = []
    for seat in (1, 2):
        v = session.observe(seat)
        units = [(e["actor"], e["kind_name"], e["pos"]) for e in events
                 if e["event"] == "spawn" and e["tick"] == 0 and e.get("owner") == seat
                 and e["foundation"] is False]
        tc, = [actor for actor, kind, _ in units if kind == "town_center"]
        orders = [dict(tick=record.beat.tick, actor=tc, serial=r.serial, source=r.command.source,
                       accepted=r.accepted, verb=r.command.order.verb, item=r.command.order.item)
                  for records, _ in turns if seat in records for record in (records[seat],)
                  for r in record.replies if r.command.order.actor == tc]
        jobs = [e for e in events if e["actor"] == tc
                and e["event"] in ("queued", "accepted", "rejected", "trained", "cancelled", "interrupted")]
        seats.append(dict(seat=v.owner, initial=units, orders=orders, events=jobs, food=v.stock[0],
                          villagers=[u.id for u in v.own if u.kind == "villager"]))
    return dict(training_eligible=False, width=len(session.terrain[0]), seats=seats)


def audit(data, ticket, end, episode):
    """Recompute each seat's queue charge and completion, including the non-policy seat."""
    require(type(ticket) is DiagnosticRegistration and episode.split == "diagnostic"
            and data["training_eligible"] is False and data["width"] == 68
            and len(data["seats"]) == 2 and end == dict(status="timeout", winners=[],
                tick=54, commits=9, cause="timeout"), "not a closed diagnostic pair member")
    for seat, row in enumerate(data["seats"], 1):
        units = row["initial"]
        tc, kind, point = units[0]
        expected_x = 52 if ticket.fixture.reverse == (seat == 1) else 16
        require(row["seat"] == seat and kind == "town_center" and point == [expected_x, 34]
                and [u[1] for u in units] == ["town_center", "villager", "villager", "villager", "scout"]
                and len({u[0] for u in units}) == 5, "wrong diagnostic start or ownership")
        source = "policy" if seat == 1 else "rule"
        require(row["orders"] == [dict(tick=0, actor=tc, serial=[1, 0], source=source,
                                           accepted=True, verb="train", item="villager")],
                "wrong or duplicate town center command")
        require(len(row["events"]) == 3, "missing or duplicate job event")
        queued, accepted, done = row["events"]
        require(queued == dict(tick=0, actor=tc, event="queued", item="villager", cost=[50, 0, 0, 0])
                and accepted == dict(tick=0, actor=tc, owner=seat, event="accepted",
                                     verb="train", item="villager", point=None, target=0, reason="")
                and done == dict(tick=50, actor=tc, owner=seat, event="trained",
                                 kind_name="villager", target=done["target"]),
                "unmatched seat payment or completion")
        originals = {actor for actor, kind, _ in units if kind == "villager"}
        require(row["food"] == 150 and len(row["villagers"]) == 4
                and done["target"] not in {u[0] for u in units}
                and set(row["villagers"]) == originals | {done["target"]},
                "unmatched debit or produced villager")
        if seat == 1:
            payments = [(d.trace.opening.tick, o.payment, o.cost, o.completed) for d in episode.decisions
                        for o in d.outcomes if o.action.actor == tc and o.action.verb == "train"]
            require(payments == [(0, "paid", (50, 0, 0, 0), 50)], "trajectory debit mismatch")
    require(not ({u[0] for u in data["seats"][0]["initial"]} &
                 {u[0] for u in data["seats"][1]["initial"]}), "shared unit identity")

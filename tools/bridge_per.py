"""Append an observation pass *after* the original 0.6.2 final skip target.

No new orders or base variables. Every loop is bounded by the current DUC list,
not by the player count. The focus strategic number is restored on all paths.
"""
from tools.learned_scores import _format_rule

START = 8867
END = "exit"
RESET = "(up-full-reset-search)"
TRUE = "(true)"
TILE = "(up-point-explored 12920 c:== explored-visible)"
# Field order is shared with bridge_src/take.xs. Read owner, status and ID on each row.
DATA = ("unique-id", "player", "precise-x", "precise-y", "hitpoints", "maxhp", "range",
        "object-id", "class-id", "action", "target-unique-id", "precise-move-x",
        "precise-move-y", "carry", "resource", "garrisoned", "status", "gather-type",
        "base-attack")
FIELDS = [f"(up-get-object-data object_data-{key} {12901 + i})" for i, key in enumerate(DATA)]
LOOK = "(up-set-precise-target-point 12218)"
HERE = "(up-compare-goal 12218 c:>= 0)"
COMBAT = "(up-compare-goal 12204 c:>= 3)"


def goal(slot, value):
    return f"(goal {slot} {value})"


def setg(slot, value):
    return f"(set-goal {slot} {value})"


def skip(label):
    return "(up-jump-direct c: {" + label + "})"


def call(name):
    return f'(xs-script-call "{name}")'


class Code:
    def __init__(self):
        self.rows, self.labels = [], {}

    def at(self, label):
        if label in self.labels:
            raise ValueError("duplicate jump target")
        self.labels[label] = START + len(self.rows)

    def add(self, predicate, *actions):
        facts = [predicate] if isinstance(predicate, str) else predicate
        self.rows.append(_format_rule(facts, list(actions)))

    def text(self):
        return ("\n".join(self.rows) + "\n").format_map(self.labels)


def _read(p, name, role, *, remote=False, cap=40, first=False):
    """Only a successful non-stale selection on a currently lit tile enters XS."""
    total, which = (12214, "remote") if remote else (12212, "local")
    p.add(TRUE, "(up-get-search-state 12212)", setg(12216, 0), setg(12229, role))
    # A full search list may hide a longer tail. Never silently count it as complete.
    if not first:
        p.add(f"(up-compare-goal {total} c:>= {cap})", setg(12228, 1), skip("restore"))
    p.at(name + "loop")
    p.add(f"(up-compare-goal 12216 g:>= {total})", skip(name + "end"))
    p.add(TRUE, setg(12922, 0), setg(12920, -1), setg(12921, -1))
    p.add(f"(up-set-target-object search-{which} g: 12216)",
          "(up-get-point position-curr-object 12920)", setg(12922, 1))
    p.add(goal(12922, 0), setg(12228, 1), skip("restore"))
    p.add(TILE, *(setg(i, -1000000) for i in range(12901, 12913)))
    p.add(TILE, *(setg(i, -1000000) for i in (*range(12913, 12920), 12923, 12924)))
    p.add(TILE, *FIELDS[:12])
    p.add(TILE, *FIELDS[12:], "(up-get-object-data object_data-unique-id 12923)",
          "(up-get-object-data object_data-min-range 12924)", setg(12228, 1), call("abTake"))
    p.add(goal(12228, 1), skip("restore"))
    if role == 0:
        p.add(HERE, skip(name + "end"))
    p.add(TRUE, "(up-modify-goal 12216 c:+ 1)", skip(name + "loop"))
    p.at(name + "end")


def _camp(p):
    p.add(TRUE, "(up-get-fact resource-amount amount-wood 12222)", RESET,
          "(up-filter-include -1 actionid-gather -1 -1)", "(up-find-local c: class-villager c: 40)")
    # This preliminary list selects just an anchor, not a population count.
    _read(p, "anchor", 0, first=True)
    p.add(goal(12218, -1), skip("restore"))
    p.add(TRUE, RESET, LOOK, "(up-filter-distance c: -1 c: 8)",
          "(up-find-local c: class-villager c: 40)")
    _read(p, "crew", 1)
    p.add(TRUE, RESET, LOOK, "(up-filter-distance c: -1 c: 26)",
          "(up-find-local c: town-center c: 12)")
    p.add(goal(12204, 1), "(up-find-local c: lumber-camp c: 12)")
    p.add(goal(12204, 2), "(up-find-local c: mining-camp c: 12)")
    _read(p, "depot", 2, cap=12)
    # Reduce a dense patch before sampling it. Keep the same centre and no hidden nodes.
    for radius in (4, 2):
        p.add(TRUE, RESET, LOOK, f"(up-filter-distance c: -1 c: {radius})")
        p.add(goal(12221, 1), "(up-filter-status c: status-ready c: list-active)",
              "(up-find-resource c: amount-wood c: 17)")
        p.add(goal(12221, 2), "(up-filter-status c: status-resource c: list-active)",
              "(up-find-resource c: amount-stone c: 17)")
        p.add(goal(12221, 3), "(up-filter-status c: status-resource c: list-active)",
              "(up-find-resource c: amount-gold c: 17)")
        if radius == 4:
            p.add(TRUE, "(up-get-search-state 12212)")
            p.add("(up-compare-goal 12214 c:< 17)", skip("patch"))
    p.at("patch")
    _read(p, "node", 3, remote=True, cap=17)
    p.add(TRUE, skip("restore"))


def _battle(p):
    p.at("battle")
    p.add("(not (and (player-in-game target) (stance-toward target diplomacy_stance-enemy)))",
          setg(12228, 1), skip("restore"))
    p.add(TRUE, RESET, "(up-modify-sn sn-focus-player s:= sn-target-player)")
    for i, unit in enumerate(("knight", "battering-ram", "galley"), 3):
        p.add(goal(12204, i), f"(up-find-local c: {unit} c: 1)")
    _read(p, "unit", 4, first=True)
    p.add(goal(12218, -1), skip("restore"))
    p.add(TRUE, RESET)
    p.add(goal(12204, 5), "(up-find-local c: dock c: 1)")
    p.add("(up-compare-goal 12204 c:< 5)", "(up-find-local c: town-center c: 1)")
    _read(p, "home", 7, first=True)
    p.add(TRUE, RESET, LOOK, "(up-filter-distance c: -1 c: 12)",
          "(up-find-local c: class-all-units c: 40)")
    _read(p, "support", 5)
    p.add(TRUE, RESET, LOOK, "(up-filter-distance c: -1 c: 16)",
          "(up-find-remote c: class-all-units c: 40)")
    _read(p, "enemy", 6, remote=True)


def render():
    p = Code()
    p.add(TRUE, "(up-get-fact 0 0 12200)")
    for stop in ("(up-compare-goal 12200 g:< 12206)", "(up-compare-goal 12201 c:>= 21000)",
                 "(not (goal 12202 0))"):
        p.add(stop, skip(END))
    p.add(TRUE, "(up-modify-goal 12201 c:+ 1)", "(up-modify-goal 12203 c:= my-player-number)",
          setg(12204, 1), setg(12205, 0), setg(12208, 0), setg(12209, -1), call("abPulse"))
    p.add(goal(12205, 2), skip("report"))
    p.add("(not (goal 12205 1))", skip("failure"))
    p.add(TRUE, "(up-modify-goal 12210 s:= sn-focus-player)",
          "(up-modify-goal 12211 s:= sn-target-player)", setg(12218, -1), setg(12219, -1),
          "(up-get-point position-targeting-point 12250)")
    p.add(COMBAT, skip("battle"))
    _camp(p)
    _battle(p)
    p.at("restore")
    p.add(TRUE, RESET, "(up-modify-sn sn-focus-player g:= 12210)")
    p.add(["(up-compare-goal 12250 c:>= 0)", "(up-compare-goal 12251 c:>= 0)"],
          "(up-set-target-point 12250)")
    p.add(TRUE, call("abSubmit"))
    p.add(goal(12205, 2), skip("report"))
    p.at("failure")
    # Leave the original script running even when no XS receipt ever arrives.
    p.add(TRUE, setg(12202, 1), "(up-modify-goal 12208 g:= 12201)",
          "(up-modify-goal 12208 c:* 100000)", "(up-modify-goal 12252 g:= 12203)",
          "(up-modify-goal 12252 c:* 1000)", "(up-modify-goal 12208 g:+ 12252)",
          "(up-modify-goal 12252 g:= 12204)", "(up-modify-goal 12252 c:* 100)",
          "(up-modify-goal 12208 g:+ 12252)", "(up-modify-goal 12208 c:+ 2)")
    p.at("report")
    p.add(TRUE, '(up-log-data 0 "AB63 %d" g: 12208)')
    p.at(END)
    p.add(TRUE, "(do-nothing)")
    return p.text()

"""Static PER rule and nested-element budget audit for flat standalone entries.

Counts only self-contained unconditional flat PER scripts using Python's stdlib
and the project's standalone S-expression reader. Never executes scripts,
follows load/include directives, expands preprocessors, or downloads assets.
"""
from __future__ import annotations

import argparse, json, re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from sim.per.language import ScriptError, _forms
from tools.check_static import unpack

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = ROOT / "candidates/AOE2_BOT-Commanders-056.zip"
RULE_LIMIT, ELEMENT_LIMIT = 10_000, 32
UNARY_OPS, LOGICAL_OPS = frozenset(("not",)), frozenset(("not", "and", "or", "nand", "nor", "xor", "xnor"))
EXTERNAL_FORMS = frozenset(("load", "load-random", "include"))
TOP_ONLY = frozenset(("defrule", "defconst")) | EXTERNAL_FORMS
JUMP_KEYS = ("up-jump-direct", "up-jump-direct-const", "up-jump-direct-dynamic",
             "up-jump-rule", "up-jump-dynamic", "up-get-rule-id")
IDENT = re.compile(r"[a-z][a-z0-9_-]*")
DIAG_TOKEN = re.compile(r'\s+|;[^\r\n]*|#[^\r\n]*|"(?:[^"\\\r\n]|\\[^\r\n])*"|[()]|[^\s();"]+')


def _label(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def _has_directive(node) -> bool:
    return any(_has_directive(x) for x in node) if isinstance(node, tuple) else isinstance(node, str) and node.startswith("#")


def _scalar(args: tuple) -> bool:
    return all(isinstance(x, str) and not x.startswith("#") and x != "=>" for x in args)


def _diagnose(text: str) -> list[str]:
    stack, pos, reasons, err = [[]], 0, set(), False
    for m in DIAG_TOKEN.finditer(text):
        if pos != m.start():
            err = True
            break
        pos, tok = m.end(), m.group()
        if tok.isspace() or tok.startswith(";"):
            continue
        if tok.startswith("#"):
            reasons.add("preprocessor")
        elif tok == "(" and len(stack) < 64:
            stack.append([])
        elif tok == ")" and len(stack) >= 2 and stack[-1]:
            stack[-2].append(tuple(stack.pop()))
        elif tok in "()" or len(stack) == 1:
            err = True
            if tok in "()":
                break
        else:
            stack[-1].append(tok if tok.startswith('"') else tok.lower())
    reasons.update(f[0] for f in stack[0] if isinstance(f, tuple) and f and isinstance(f[0], str) and f[0] in EXTERNAL_FORMS)
    if err or len(stack) != 1 or pos != len(text) or not reasons:
        reasons.add("parse_error")
    return sorted(reasons)


def _count_clause(node, action: bool, jumps: dict[str, int], reasons: set[str]) -> int | None:
    if not isinstance(node, tuple) or not node or not isinstance(node[0], str):
        return reasons.add("parse_error")
    op, args = node[0], node[1:]
    if op in EXTERNAL_FORMS:
        return reasons.add(op)
    if op in TOP_ONLY or not IDENT.fullmatch(op):
        return reasons.add("parse_error")
    if not action and op in LOGICAL_OPS:
        if len(args) != (1 if op in UNARY_OPS else 2):
            return reasons.add("parse_error")
        subs = [_count_clause(child, False, jumps, reasons) for child in args]
        return None if None in subs else 1 + sum(subs)
    if (action and op in LOGICAL_OPS) or not _scalar(args):
        return reasons.add("parse_error")
    if action and op == "up-jump-direct":
        jumps[op] += 1
        jumps["up-jump-direct-const" if args and args[0] == "c:" else "up-jump-direct-dynamic"] += 1
    elif action and op in jumps:
        jumps[op] += 1
    return 1


def _entry(name: str, raw: bytes, **fields) -> dict:
    return {
        "name": name, "bytes": len(raw), "sha256": sha256(raw).hexdigest(),
        "complete": False, "status": "incomplete", "reasons": [],
        "rules": None, "rule_headroom": None, "over_rule_limit": None, "rules_over_limit": None,
        "max_elements": None, "max_elements_rule": None, "element_headroom": None,
        "over_element_limit_rules": None, "within_budget": None, "jump_risk": "unknown", "jumps": None,
        **fields,
    }


def audit_source(source: str | bytes, name: str = "<memory>") -> dict:
    """Audit one flat standalone PER script without executing or expanding it."""
    raw = source.encode("utf-8") if isinstance(source, str) else source
    if not isinstance(raw, bytes):
        raise TypeError("expected str or bytes")
    try:
        forms = _forms(raw.decode("utf-8-sig"))
    except UnicodeDecodeError:
        return _entry(name, raw, reasons=["parse_error"])
    except ScriptError:
        return _entry(name, raw, reasons=_diagnose(raw.decode("utf-8-sig")))
    if not forms:
        return _entry(name, raw, reasons=["empty"])

    reasons, jumps = set(), {key: 0 for key in JUMP_KEYS}
    rules = max_el = max_rule = over_el_rules = 0
    for form in forms:
        if _has_directive(form):
            reasons.add("preprocessor")
            continue
        head = form[0] if form else None
        if not isinstance(head, str) or not IDENT.fullmatch(head):
            reasons.add("parse_error")
        elif head in EXTERNAL_FORMS:
            reasons.add(head)
        elif head == "defconst":
            if len(form) != 3 or not isinstance(form[1], str) or not IDENT.fullmatch(form[1]) or not _scalar(form[2:]):
                reasons.add("parse_error")
        elif head == "defrule":
            sep = form.index("=>") if form.count("=>") == 1 else -1
            facts, actions = (form[1:sep], form[sep + 1:]) if sep > 0 else ((), ())
            if not facts or not actions:
                reasons.add("parse_error")
                continue
            rules += 1
            counts = ([_count_clause(x, False, jumps, reasons) for x in facts]
                      + [_count_clause(x, True, jumps, reasons) for x in actions])
            if None not in counts:
                total = sum(counts)
                if total > max_el:
                    max_el, max_rule = total, rules
                over_el_rules += int(total > ELEMENT_LIMIT)
        else:
            reasons.add("unsupported_form")

    if reasons or rules == 0:
        return _entry(name, raw, reasons=sorted(reasons or {"no_rules"}))
    over_rule = rules > RULE_LIMIT
    within = not over_rule and over_el_rules == 0
    risk = ("high" if (jumps["up-jump-direct"] or jumps["up-jump-dynamic"] or jumps["up-get-rule-id"])
            else "medium" if jumps["up-jump-rule"] else "none")
    return _entry(name, raw, complete=True, status="ok" if within else "over_budget",
                  rules=rules, rule_headroom=RULE_LIMIT - rules, over_rule_limit=over_rule,
                  rules_over_limit=max(0, rules - RULE_LIMIT), max_elements=max_el,
                  max_elements_rule=max_rule, element_headroom=ELEMENT_LIMIT - max_el,
                  over_element_limit_rules=over_el_rules, within_budget=within,
                  jump_risk=risk, jumps=jumps)


def _report(source: Path, entries: list[dict], archive_sha256: str | None = None) -> dict:
    complete = [e for e in entries if e["complete"]]
    full, over = bool(entries) and len(complete) == len(entries), sum(e["within_budget"] is False for e in complete)
    summary = {
        "entries": len(entries), "complete_entries": len(complete),
        "within_budget_entries": sum(e["within_budget"] is True for e in complete),
        "over_budget_entries": over, "incomplete_entries": len(entries) - len(complete),
        "max_rules": max(e["rules"] for e in complete) if full else None,
        "min_rule_headroom": min(e["rule_headroom"] for e in complete) if full else None,
        "max_elements": max(e["max_elements"] for e in complete) if full else None,
        "min_element_headroom": min(e["element_headroom"] for e in complete) if full else None,
        "over_element_limit_rules": sum(e["over_element_limit_rules"] for e in complete) if full else None,
        "jump_risk_entries": sum(e["jump_risk"] in ("medium", "high") for e in complete),
        "all_ok": full and over == 0,
    }
    out = {"source": _label(source), "limits": {"rules": RULE_LIMIT, "elements_per_rule": ELEMENT_LIMIT},
           "summary": summary, "entries": entries}
    return {**out, "archive_sha256": archive_sha256} if archive_sha256 is not None else out


def audit_archive(path: Path, *, strict: bool = False) -> dict:
    archive = Path(path)
    if strict:
        with TemporaryDirectory() as tmp:
            unpack(archive, Path(tmp))
    with ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("corrupt archive")
        per_names = sorted(n for n in bundle.namelist() if n.lower().endswith(".per"))
        if len(per_names) != len({n.lower() for n in per_names}):
            raise ValueError("duplicate or case-colliding .per entry")
        entries = [audit_source(bundle.read(n), name=n) for n in per_names]
    return _report(archive, entries, sha256(archive.read_bytes()).hexdigest())


def audit_path(path: Path, *, strict: bool = False) -> dict:
    target = Path(path)
    return (audit_archive(target, strict=strict) if target.suffix.lower() == ".zip"
            else _report(target, [audit_source(target.read_bytes(), name=target.name)]))


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("target", type=Path, nargs="?", default=DEFAULT_ARCHIVE)
    cli.add_argument("--strict", action="store_true", help="enforce check_static flat-package layout on ZIPs")
    cli.add_argument("--check", action="store_true", help="exit non-zero if any entry is incomplete or over budget")
    args = cli.parse_args(argv)
    report = audit_path(args.target, strict=args.strict)
    print(json.dumps(report, indent=2))
    return 0 if (not args.check or report["summary"]["all_ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""描述看到至少三名掷矛时，封建步弓请求未改令的观测条件。

输入由主控从一场本席记录整理好；本模块只计数，不推断因果，也不下令。
"""

from __future__ import annotations

# 未改令条件：(输出键, 输入键, 表示受限的取值)，顺序即 first 的判定顺序。
GATES = (
    ("site", "ready", False),
    ("permission", "allowed", False),
    ("cooldown", "cooling", True),
    ("food", "food_ok", False),
    ("wood", "wood_ok", False),
    ("inactive", "active", False),
)
FIELDS = ("switched", "escrow", *(field for _, field, _ in GATES))


def _check(rows: list[dict[str, object]]) -> None:
    if type(rows) is not list:
        raise TypeError("rows 必须是 list")
    if not rows:
        raise ValueError("rows 不能为空")
    for index, row in enumerate(rows):
        if type(row) is not dict:
            raise TypeError(f"rows[{index}] 必须是 dict")
        for field in FIELDS:
            if field not in row:
                raise ValueError(f"rows[{index}] 缺少 {field}")
            if type(row[field]) is not bool:
                raise TypeError(f"rows[{index}].{field} 必须是 bool")


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    """汇总改令数，以及未改令请求的可叠加条件、首个条件和备用许可。

    成功改令会立刻写入新冷却，所以已改令行只计入 switched，不解释其余字段。
    escrow 是备用许可的测量值，不代表可以下单。
    """
    _check(rows)
    kept = [row for row in rows if not row["switched"]]
    overlap = {name: 0 for name, _, _ in GATES}
    first = {**overlap, "other": 0}
    for row in kept:
        unmet = [name for name, field, blocked in GATES if row[field] is blocked]
        for name in unmet:
            overlap[name] += 1
        first[unmet[0] if unmet else "other"] += 1

    escrow_only = [row for row in kept if not row["allowed"] and row["escrow"]]
    no_other_gates = [
        row for row in escrow_only
        if row["ready"] and not row["cooling"] and row["food_ok"] and row["wood_ok"]
    ]
    return {
        "requests": len(rows),
        "switched": len(rows) - len(kept),
        "kept": len(kept),
        "overlap": overlap,
        "first": first,
        "escrow_only": len(escrow_only),
        "escrow_without_other_gates": len(no_other_gates),
        "escrow_active": sum(row["active"] for row in no_other_gates),
    }

# 单机回传探针草稿

2026-12-29 · [实验说明、失败定位及下一阶段](llm-live-probe.md) · [计划表](../ROADMAP.md)

**历史草稿。** 新版采用[项目内程序和离线复核](live-probe-results.md)，以下代码仅保留早期设计记录。Windows 临时目录已经验证新版文件交换，尚待游戏宿主。

这是一份供隔离试验的单文件草稿。只验证整数往返，未发指令、未调用大语言模型、未安装或启动游戏。未在目标设备编译执行。不要放进普通模组、多人房间或回放。实机验证只使用新版探针。

## 使用步骤

1. 把下方完整 Python 代码保存为新空目录中的 `probe.py`。选择本机已确认写入旧遥测文件的 profile 目录和探针 AI 的实际席位。游戏关闭时启动答复器。示例中的路径及席位是占位值。
2. 在独立测试配置中仅安装新生成的 `ABPxxxxxxx` 模组目录。拷贝到相应账户的 `mods/local`，保留原模组和 AI。另两个文件留在 profile。先有 Python 预写的 `ABRxxxxxxx.xsdat`，预期游戏随后生成 `ABPxxxxxxx.xsdat`。若本机输出文件名与预期不同，先核对位置，不能随意改读其他日志。
3. 启动单人遭遇战，仅一个席位放探针 AI，其余为正常玩家或 AI。正常速度，开局后不读档、不重开。脚本从就绪起计 600 墙钟秒。探针没有运营行为，不能测胜率。不要复用旧会话名。
4. 等待结果并核查 PER 的 Goal 111。保存本次生成的模组、两个专属数据文件、本地 `.jsonl`、游戏版本、实际 AI 席位、速度和异常报告。`PASS FILE LOOP ONLY` 表示日志满足协议，最后一笔关闭文件的状态还要核对。失败时保留证据和临时文件名，该草稿不会清理 profile 或自动卸载模组。

```powershell
py -3.11 -I -B probe.py 2 "D:\实际账户目录\profile"
```

## 代码

只使用标准库。在当前目录创建全新模组子目录和跟踪日志，在传入的目录创建会话专属回复文件并通过同目录临时文件替换它。若发现同名文件、非预期写入、进程共享冲突超过重试上限或异常回执，停止本次测试。协议只面向可信的本地隔离目录，不提供对恶意写入的认证或防护。

```python
"""Run once from a new scratch directory. The game and network are never started."""
import json
import os
import secrets
import struct
import sys
import tempfile
import time
from pathlib import Path

if len(sys.argv) != 3:
    raise SystemExit("Usage: probe.py SEAT EXISTING_PROFILE_DIRECTORY")
P = int(sys.argv[1])
root = Path(sys.argv[2])
if P not in range(1, 9) or root.is_symlink() or not root.is_dir():
    raise SystemExit("Check seat and profile")
R = 1000000 + secrets.randbelow(9000000)
A, B = f"ABP{R}", f"ABR{R}"
tx, rx = (root / f"{s}.xsdat" for s in (A, B))
if any(p.exists() or p.is_symlink() for p in (tx, rx)):
    raise SystemExit("Name collision")
common = Path(A) / "resources" / "_common"
Path(A).mkdir()
for sub in ("ai", "xs"):
    (common / sub).mkdir(parents=True)


def emit(sub, ext, data):
    s = data.replace("@AI", A).replace("@RX", B).replace("@RUN", str(R)).replace("@P", str(P))
    with (common / sub / (A + ext)).open("xb") as output:
        output.write(s.replace("\n", "\r\n").encode("ascii"))


emit("ai", ".ai", "")
emit("ai", ".per", '''(include "@AI.xs")
(defrule
    (true)
=>
    (up-modify-goal 100 c:= my-player-number)
    (up-get-fact game-time 0 101)
)
(defrule
    (up-compare-goal 112 c:!= 21907)
=>
    (up-modify-goal 112 c:= 21907)
    (up-modify-goal 102 c:= 0)
    (up-modify-goal 104 c:= 3)
    (up-modify-goal 105 c:= 0)
    (up-modify-goal 106 c:= 0)
    (up-modify-goal 107 c:= 0)
    (up-modify-goal 111 c:= 0)
)
(defrule
    (up-compare-goal 100 c:== @P)
    (up-compare-goal 111 c:== 0)
    (up-compare-goal 101 g:>= 104)
    (up-compare-goal 102 c:<= 10)
=>
    (up-modify-goal 104 g:= 101)
    (up-modify-goal 104 c:+ 1)
    (up-modify-goal 106 c:= 0)
    (xs-script-call "lpTick")
)
(defrule
    (up-compare-goal 111 c:== 0)
    (up-compare-goal 106 c:> 0)
=>
    (up-modify-goal 107 g:= 106)
    (up-modify-goal 106 c:= 0)
    (xs-script-call "lpAck")
    (up-modify-goal 107 c:= 0)
)
''')
emit("xs", ".xs", '''void lpWrite(int lpN = 0) {
    if (xsWriteInt(lpN) == false) { xsSetGoal(111, 2); }
}
void lpLog(int lpK = 0, int lpV = 0) {
    int lpSelf = xsGetGoal(100);
    xsSetContextPlayer(lpSelf);
    if (xsCreateFile(true)) {
        lpWrite(21601);
        lpWrite(@RUN);
        lpWrite(lpSelf);
        lpWrite(xsGetGoal(102));
        lpWrite(xsGetGoal(103));
        lpWrite(xsGetGoal(101));
        lpWrite(lpK);
        lpWrite(lpV);
        lpWrite(21602);
        xsSetContextPlayer(-1);
        if (xsCloseFile() == false) { xsSetGoal(111, 3); }
    } else {
        xsSetContextPlayer(-1);
        xsSetGoal(111, 1);
    }
}
void lpNext() {
    xsSetGoal(105, 0);
    xsSetGoal(102, xsGetGoal(102) + 1);
}
void lpRead() {
    int lpSelf = xsGetGoal(100);
    int lpQ = xsGetGoal(102);
    int lpBorn = xsGetGoal(103);
    if (lpQ == 0) { lpBorn = 0; }
    xsSetGoal(109, 1);
    xsSetContextPlayer(lpSelf);
    if (xsOpenFile("@RX")) {
        xsSetGoal(109, 2);
        if (xsGetFileSize() == 36) {
            int lpHead = xsReadInt();
            int lpRun = xsReadInt();
            int lpSeat = xsReadInt();
            int lpSeq = xsReadInt();
            int lpSince = xsReadInt();
            int lpEcho = xsReadInt();
            int lpKind = xsReadInt();
            int lpValue = xsReadInt();
            int lpTail = xsReadInt();
            xsSetGoal(109, 3);
            if ((lpHead == 21601) && (lpTail == 21602) && (lpKind == 2) && (lpEcho == lpValue)) {
                if (lpRun != @RUN) { xsSetGoal(109, 4); }
                else if (lpSeat != lpSelf) { xsSetGoal(109, 5); }
                else if (lpSeq != lpQ) { xsSetGoal(109, 6); }
                else if (lpSince != lpBorn) { xsSetGoal(109, 7); }
                else if (((lpQ == 0) && (lpValue == 43)) || ((lpQ > 0) && (lpValue >= 1000) && (lpValue <= 31999))) {
                    xsSetGoal(106, lpValue);
                    xsSetGoal(109, 0);
                }
            }
        }
        xsSetContextPlayer(-1);
        if (xsCloseFile() == false) {
            xsSetGoal(106, 0);
            xsSetGoal(111, 4);
        }
    } else {
        xsSetContextPlayer(-1);
    }
}
void lpTick() {
    int lpNow = xsGetGoal(101);
    if (xsGetGoal(105) == 0) {
        xsSetGoal(103, lpNow);
        xsSetGoal(105, 1);
        xsSetGoal(109, 9);
        lpLog(1, 0);
    } else if (lpNow >= (xsGetGoal(103) + 6)) {
        lpLog(4, xsGetGoal(109));
        lpNext();
    } else {
        lpRead();
    }
}
void lpAck() {
    if (xsGetGoal(107) > 0) {
        lpLog(3, xsGetGoal(107));
        lpNext();
    }
}
''')

F = struct.Struct("<9i")


def answer(q, t, v, p=P, r=R):
    return (21601, r, p, q, t, v, 2, v, 21602)


trace = open(A + ".jsonl", "x", encoding="ascii")


def record(label, row):
    print(json.dumps([time.monotonic_ns(), label, row]), file=trace, flush=True)
    print(label, row, flush=True)


seed = answer(0, 0, 43)
previous = F.pack(*seed)
with rx.open("xb") as out:
    out.write(previous)
    out.flush()
    os.fsync(out.fileno())
record("static", seed)


def publish(row):
    global previous
    payload = F.pack(*row)
    with tempfile.NamedTemporaryFile(dir=root, prefix=B + "-", delete=False) as out:
        out.write(payload)
        out.flush()
        os.fsync(out.fileno())
    temp = Path(out.name)
    for attempt in range(8):
        try:
            if rx.is_symlink() or tx.is_symlink():
                raise SystemExit("Unexpected link")
            with rx.open("rb") as inp:
                if inp.read(F.size + 1) != previous:
                    raise SystemExit("Reply changed by another writer")
            if tx.stat().st_size != len(prefix):
                raise SystemExit("INCOMPLETE request no longer outstanding")
            os.replace(temp, rx)
        except PermissionError as exc:
            record("sharing_error", [attempt + 1, exc.errno, getattr(exc, "winerror", None)])
            if attempt == 7:
                raise
            time.sleep(0.03)
        else:
            previous = payload
            record("publish", row)
            return


print("Copy only the new mod directory", A, "then use probe AI in solo seat", P, flush=True)
prefix, wanted, births, failures = b"", {0: 43}, {}, []
rejected = {4: 5, 5: 4, 6: 4, 7: 6, 9: 6}
end = time.monotonic() + 600
last = 0

while len(prefix) < 22 * F.size:
    if time.monotonic() >= end:
        raise SystemExit("INCOMPLETE see trace and PER goal 111")
    time.sleep(0.04)
    if tx.is_symlink():
        raise SystemExit("Unexpected link")
    try:
        with tx.open("rb") as inp:
            raw = inp.read(22 * F.size + 1)
    except (FileNotFoundError, PermissionError):
        continue
    if not raw.startswith(prefix) or len(raw) > 22 * F.size:
        raise SystemExit("Output changed or reused")
    while len(raw) >= len(prefix) + F.size:
        index = len(prefix) // F.size
        row = F.unpack_from(raw, len(prefix))
        prefix += F.pack(*row)
        record("game", row)
        h, r, p, q, born, now, kind, value, foot = row
        if ((h, r, p, q, foot) != (21601, R, P, index // 2, 21602)
                or now <= last or born < 3 or now < born):
            raise SystemExit("Invalid trace")
        last = now
        if index % 2 == 0:
            if (kind, value, born) != (1, 0, now):
                raise SystemExit("Expected a request")
            births[q] = born
            if q in (0, 6, 9):
                continue
            token = 1000 + secrets.randbelow(31000)
            while token in wanted.values():
                token = 1000 + secrets.randbelow(31000)
            wanted[q] = token
            if q == 4:
                publish(answer(q, born, token, p=P % 8 + 1))
            elif q == 5:
                publish(answer(q, born, token, r=R + 1))
            elif q == 7:
                publish(answer(6, births[6], token))
            else:
                publish(answer(q, born, token))
        else:
            if born != births[q] or kind not in (3, 4):
                raise SystemExit("Expected a receipt or timeout")
            if q in rejected:
                good = kind == 4 and value == rejected[q] and now - born >= 6
            else:
                good = kind == 3 and value == wanted[q] and 0 < now - born < 6
            if not good:
                failures.append(q)
                if kind == 3:
                    raise SystemExit(f"UNSAFE receipt {q}")

trace.close()
if failures:
    raise SystemExit(f"INCOMPLETE sequences {failures}")
print("PASS FILE LOOP ONLY", A)
```

## 已做和未做的检查

在与游戏隔离的 JavaScript 环境，从上述脚本文本抽取四条 PER 规则，用简化规则解释器模拟读取、比较、改 Goal 与调用。将 XS 变量和函数声明转为 JavaScript，文件函数使用内存替身，检查上下文、独占打开与关闭。对模拟日志按小端 32 位有符号整数打包，再遍历全部单切点。此项只核查控制逻辑与协议设计，未运行 Python、PER 解释器、XS 编译器、Windows 文件系统或 DE。

| 复查项 | 条件 | 观察 |
| --- | --- | --- |
| 正常 | 8 席 × 初值 0 或 −1 × 每 1 或 2 游戏秒扫描 × 单次或同秒重复扫描 | 64/64 的 22 帧次序、时钟、回执、拒绝及文件关闭计数相符 |
| 异常 | 每组加入 21 类异常。短包、长包、错误会话、席位、序号、时间、重复值、类型、头尾、令牌上下界、冻结文件、缺文件、错席启动、创建、写入、两类关闭失败、缺 PER 确认和恰好到期 | 1,344/1,344 满足对应拒绝或错误状态。故障注入核对出错序号，不表示所有后续请求都已恢复 |
| 分帧 | 792 字节，从 0 到 792 每个位置切开再拼接 | 793/793 恢复同样 22 帧 |

实际使用者应以原生运行日志为准。任何语法差异、路径不符、缓存或锁冲突都需据实记录。离线替身无法检验游戏能否看到外部更改。

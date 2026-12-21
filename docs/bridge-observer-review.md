# 0.6.3 采集逻辑离线边界评审
基线：`ce8683d6bb0020bb9d619dde5c9c78ea8bacf51f`（以下路径均在 `tools/` 下，不改实现）。

1. 目标与玩家绑定：`bridge_per.py:115-117,130` 直读 `sn-target-player`、仅查单向敌对且单席扫 `class-all-units`，违 `learned_priority.py:122-134`（用 `sn 363` 与双向敌对）。触发：城堡选址改写 SN249 或 2v1 他席近敌。证据：强。反例：2v1 敌3全漏、临时非敌触 `12228=1`。实机：#8866 SN249/363 实值、头 `defconst` 核验及 `class-all-units` 是否含建筑。

2. DUC 上下文与 Goal 隔离：`bridge_per.py:144-154` 清空搜索表且仅恢复焦点与整格 `12250`；`learned_link.py:63`/`xs_link.py:38` 只检 `12000..12199`，未检 `bridge_audit.py:13` 的 `12200..13999`。触发：底座占该段或跨拍用 DUC。证据：强。反例：底座 `(set-goal 12201 5)` 双审均过；#8874 读前未置 `12250=-1`。实机：原版 PER 该段占用与跨拍 DUC 持久性。

3. 视野滞后与满列表：`bridge_per.py:62-74,84-108` 先找满 `cap` 再单格 `up-point-explored`；`depot` 叠扫 TC 与营地共用 `cap=12`；`anchor` 限前 40 采集村民。触发：迷雾占额、3TC+9营地达12、采集超40。证据：中强。反例：3TC+9营地误触 `12212>=12`；40农+5矿致 E04 无锚；`node` 满17缩半径改域。实机：迷雾是否入表、大建筑单格可见及敌非可见字段暴露。

4. 失效回退：`bridge_per.py:137-143,156-163` 未首拍初始化即判 `12202=0`、`12201+=1`，缺回执永久写 `12202=1` 记 `status=2`；`bridge_src/pulse.xs:30,78` 依赖首拍 `12235=0` 且 `abReset` 失败无回执。触发：初值非0或 `seq>31` 无回执。证据：强。反例：初值 `-1` 致 #8870 静默跳出；`12201=-1` 出 `AB63 1102` 遭 `bridge_log` 拒收。实机：新局/读档 Goal 初值与多 AI 隔离。

5. 程序跳转与审计：`bridge_per.py:8` 硬编 `START=8867`，`xs_link.py:75,85` 仍锁 `xs=2,rules=8867`；`bridge_audit.py:123-132,170` 仅检区间。触发：0.6.2 改规则数或追加死循环/未还原焦点/超32元素。证据：强。反例：自跳 `8867`、单改焦点、40动作规则均过 `audit`；0.6.2 变1条令50跳转错位。实机：单拍回跳上限与 9005 条规则耗时。

6. 订单绑定与时钟：`bridge_actions.py:30` 将 `immediate` 归 `site`，但 `bridge_orders.py:32,78,99-103` `POINT` 漏 `immediate`、`self._now` 全局先于 `owner` 推进、点类未禁 `target>=0`。触发：E03/E04 传 `target=-1` 或越权大 `now`。证据：强。反例：`immediate` 返 `target`；错 `owner` `now=9999` 致他席永久 `clock`；`withdraw` `target=actor` 返 `issue`。实机：执行层坐标约定与跨席时钟。

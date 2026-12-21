# 断开教师后的整局配对离线评估（`tools/sim_policy_pair.py`）

[工具实现](../tools/sim_policy_pair.py) · [离线测试](../tests/test_sim_policy_pair.py) · [对局生成](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/match.py) · [赛后对账](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/accounting.md) · [突袭复盘](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/raid_report.md) · [超时归因](https://github.com/Halo103109/AOE2_sim/blob/afc48bef5a3fb1e8087c159e9d6ae9966ef60394/sim/timeout_report.md)

**仅用于离线模拟器的策略配对回归，不创建学生、不额外拟合、不写原始轨迹文件，也不宣称任何实机强度。** 模块仅依赖 Python 3.11+ 标准库与 `sim/` 公开接口，独立于具体模型与 `training/` 代码。

## Python 接口

```python
import json
from sim.match import Match
from tools.sim_policy_pair import identity, pair

cfg = Match(teams=(1, 1, 2), strategies=("balanced", "rush", "boom"), terrain="open", limit_s=60)
report = pair(cfg, seed=7, seat=3, candidate=my_factory, baseline=identity, rules=None, book=None)
json.dumps(report, allow_nan=False)
```

### 工厂与回调约束

- **`pair(cfg, seed, seat, candidate, baseline, *, rules=None, book=None) -> dict`**
  - `cfg` 须为 `sim.match.Match`；`seed` 为非负整数；`seat` 为 `1..len(cfg.teams)` 的规范席位号（canonical seat）。
  - `candidate` 与 `baseline` 均为只接受三个位置参数 `(base_controller, rules, terrain)` 的工厂，其中 `base_controller` 为 `sim.match.setup` 为该局该席新创建的基线控制器，`rules` 为 `sim.Rules`，`terrain` 为不可变的公开地形行元组 `world.grid.rows`。
  - 工厂返回仅接受单个 `View`（或 `SystemsView`）参数的回调，返回 `sim.Order` 可迭代对象。回调不接触 `World`、裁判事件或其他席位控制器。

## 隔离、方向反转与映射校对

1. **每方向四次独立初始化**：在正向（`reverse=False`）与镜像反向（`reverse=True`）下，分别为 `baseline` 与 `candidate` 调用全新的 `sim.match.setup(..., trace=True, reverse=reverse)`，并传入深拷贝后的 `book`。
2. **同初态核验**：同一方向内校验 `candidate` 与 `baseline` 的初始 `world.checksum()`、首拍 `observe(seat)` 摘要、地形与玩家映射完全一致；两次方向调用各自创建新的策略回调实例，避免跨方向或跨臂泄漏历史状态。
3. **规范席位与镜像映射校对**：两方向均控制同一个 canonical `seat`（不把 `reverse=True` 误当成席位编号对换）。对所有 `1..N` 席逐项校对 `Slot`（`id`/`team`/`side`/`civ`/`age`/`cap`/初始库存）与策略名，并校对反向地形为正向地形的水平镜像、各席 `home` 为 `(width - x, y)`、`facing` 取反，兼容单挑、2v1 不对称队伍、多文明/多时代/非零 `rotation`、海岸与岛屿地图。
4. **冻结别席控制器**：所有 `k != seat` 的席位始终保留 `setup` 产生的原始控制器（`Governor` 或 `IslandGovernor`）。只读观测包装在不改变指令的前提下核对两点：静态控制元信息全程未变；在两臂从第 0 拍起的相同 `View` 前缀上，别席发出的指令摘要逐拍完全一致（`mismatched_order_ticks_on_same_view == 0`）。当试验干预通过视野被对手察觉后，如实记录 `first_view_divergence_tick`。

## 行动与实际结果分离计分（`sim.policy_pair.v1`）

报告严格可 JSON 序列化（`allow_nan=False`），仅输出摘要与 SHA-256 哈希，不包含原始事件轨迹列表，也不写盘。

| 区块 | 口径来源 | 本席（`seat`）与全局（`global`）区分 |
|---|---|---|
| **接令与非法命令**（`actions`） | `World.events` 的 `accepted`/`rejected` + 观测器统计，并与 `sim.accounting` 的 `rejected_orders`/`rejected_by_reason` 逐席交叉核对 | `actions.seat` 记录决策次数、空决策、提交/受理/拒单总数、受理率、按动词与按原因分布、去重汇总的 `invalid_orders`（含首末拍与首个样本）及 `orders_digest`；`actions.other_seats` 单独列出冻结别席；`actions.global` 汇总全图总量与逐席计数。 |
| **伤亡**（`outcomes.*.casualties`） | `sim.accounting.summarize(world)` | 本席记录阵亡、按兵种阵亡、战损价值、击杀敌方/友方、实际造成与承受伤害、剩余血量价值；全局汇总全图并附 `by_side` 队伍汇总。 |
| **交付**（`outcomes.*.deliveries`） | `sim.accounting.summarize(world)` | 本席记录 `delivered`/`collected`/`carrying`/`cargo_lost`/`net_spent`/`stock` 及 `balanced`；全局按资源分项求和并核对 `reconciliation.ok`。 |
| **产兵**（`outcomes.*.production`） | `sim.accounting` + `sim.raid_report` 分类表 + `sim.timeout_report` | 按当前规则分类统计 `trained_total`、`trained_workers`、`trained_military`、`constructed_total`、`peak_pop`/`end_pop` 与 `can_continue_producing`，本席与全局分开呈现。 |
| **骚扰**（`outcomes.*.raiding`） | `sim.raid_report.summarize(world, samples=sampler)` | 记录对敌工人伤害/命中/击杀、对敌军事与建筑伤害（区分军事生产建筑与非军事建筑）、伤害占比及己方工人受损；全局同步汇总全图。 |
| **城镇中心射伤**（`outcomes.*.tc_fire`） | `sim.raid_report` + `RaidSampler` | 区分承受敌方城镇中心火力（命中、实际/溢出/原始伤害、直杀数、射界暴露采样数）、承受全部敌方建筑火力（含追工直杀 `deaths_with_active_attack_worker_order`）与己方城镇中心输出；全局分开合计。 |
| **冲车参战**（`outcomes.*.rams`） | `sim.raid_report` + `RaidSampler` | 区分冲车总数、造成敌方建筑伤害数、未造成建筑伤害数（细分 `ordered_without_building_damage`、`never_ordered_without_building_damage`、`rejected_only_without_building_damage`）、建筑伤害、直拆数及终局与采样活跃状态。 |
| **未决超时**（`outcomes.*.timeout`） | `sim.timeout_report.summarize(world)` | 超时一律记为 `status="timeout"`、`winners=[]`、`unresolved_timeout=true`、本席 `result="timeout"` 且 `won=false`，绝不把超时推断为胜负，并附 `primary_category`、`factors`、`combat_status`、`unknowns` 及本席存活条件标记。 |

每次运行在赛后审计前后复查 `world.checksum()` 与 `events_digest`，确认三项现有审计工具均为只读且零对账错误。

## 真实模拟小样实测

以下数值均由离线单进程运行 `tools.sim_policy_pair.pair` 实测得到，所有用例均通过全部 7 项完整性检查（`initial_states_matched`、`seat_mapping_verified`、`mirror_geometry_verified`、`other_seats_frozen`、`accounting_reconciled`、`raid_reports_clean`、`audits_read_only`）且正反向镜像一致（`candidate_mirror_exact = baseline_mirror_exact = true`）：

| 小样用例 | 房间 / 席位 / 规则 | 接令（本席受理 / 拒单，Δ） | 本席实际结果（候选 / Δ） | 全局交付 / 产兵 | 结局（正 / 反） |
|---|---|---|---|---|---|
| `1v1_identity` | `open` 1v1，60s，席 1，种子 7（默认规则） | `11 / 0`（Δ `0 / 0`） | 交付 `40`（`0`）、产兵 `2`（`0`） | `80 / 4` | 候选与基线均为 `timeout / timeout` |
| `2v1_seat3_skip_train` | `open` 2v1 `(1,1,2)`，60s，单方席 3，种子 7 | `6 / 0`（Δ `-5 / 0`） | 产兵 `0`（`-2`）、交付 `30`（`-10`） | `110 / 4`（别席照常生产交付） | 均为 `timeout / timeout` |
| `1v1_append_invalid` | `open` 1v1，60s，席 1，种子 7（第 0 拍注入非法攻击） | `11 / 1`（Δ `0 / +1`，`attack/unavailable`） | 交付 `40`（`0`）、产兵 `2`（`0`）、全部结果 Δ=`0` | `80 / 4` | 均为 `timeout / timeout` |
| `2v1_coast_resign` | `coast` 2v1 + 3 文明/3 时代/`rotation=1`，36s，席 3，种子 11（`standard`+`combined`） | `1 / 0`（Δ `-8 / 0`） | 交付 `0`（`-10`）、产兵 `0`（`-1`） | 候选 `0 / 0` | 候选 `loss / loss`（胜者 `[1,2]`）；基线 `timeout / timeout` |
| `1v1_raid_tc_ram` | `open` 1v1 时代 3 起手骑士+冲车（`shelter=2`），75s，席 1，种子 17 | `248 / 0`（Δ `+235 / 0`） | 伤亡 `6`（`+5`）、杀敌 `3`（`+3`）、骚扰工人伤 `50`/杀 `2`（`+50/+2`）、TC 射伤 `149`/直杀 `3`（`+137/+3`）、冲车有效参战 `1` 台伤 `500`（`+1/+500`） | `42 / 2`（本席 `40 / 1`） | 均为 `timeout / timeout`（对手视野分歧后别席零偏离） |

## 离线复现与测试命令

```bash
# 针对单元测试（单进程，约 7 秒）
python3 -E -S -B -m unittest tests.test_sim_policy_pair -v

# 命令行小样（输出 JSON 到标准输出，不写原始轨迹文件）
python3 -E -S -B -m tools.sim_policy_pair --teams 1,1,2 --strategies balanced,rush,boom --seat 3 --seed 7 --seconds 60 --candidate skip_train --baseline identity
python3 -E -S -B -m tools.sim_policy_pair --teams None,None --seat 1 --seed 7 --seconds 60 --candidate append_invalid --baseline identity
```

## 已知边界与局限

1. **周期采样下的暴露时长**：当 `cfg.interval * cfg.hz > 1` 时，`sim.raid_report.RaidSampler` 处于 `periodic` 采样模式，仅报告已采样拍的暴露与闲置计数，不外推拍间未观测时长（`unit_seconds` 保持 `null`）。
2. **仅记录离线模拟表现**：所有指标依赖当前加载的公开合成规则与开局配置，不代表实机表现或 AI 强度。
3. **非 `Order` 返回值快速失败**：策略返回合法 `Order` 但引擎拒绝的指令均显式记入 `rejected` 与 `invalid_orders`；若回调违反协议返回非 `Order` 对象，工具直接抛出 `TypeError` 拒绝静默吞错。

# 离线海岸舰队控制对照：盲目追击 vs 仅本席可见岸防脱离与集结

> **范围声明**：本报告仅基于仓库自有公开规则与离线合成世界（`tools/sim_coast_chain.py` + `sim/`）的 16 局配对实验，不代表《帝国时代 II》实机强度，也不冒充教师或真实对局行为。

## 1. 现有海军模块检索与防重复结论

新增前先核查了仓库现有海军实验与控制器：

- `tools/sim_coast_chain.py`：5 阶段海岸基准世界（`setup_world`）、`DefenderPolicy`、`AttackerPolicy`（含 `unblock` / `port_switch`）及只读 `ChainReferee`。
- `tools/sim_coast_view.py`：复用 `sim_coast_chain.py` 导出离线 HTML 回放。
- `tools/sim_lure.py` / `tools/sim_ports.py` / `tools/sim_pursuit.py` / `tools/sim_landing_control.py`：分别覆盖诱船视野标定、港口封锁经济实验、追击时钟审计与登陆控制。

仓库中尚无在 `sim_coast_chain.py` 相同快照上隔离比较进攻方初始舰队“盲目追击连送 vs 按本席可见岸防脱离集结再争夺”的独立对照，因此仅新增：

- `tools/sim_fleet_control.py`
- `tests/test_sim_fleet_control.py`
- `docs/sim-fleet-control.md`

未改动 `tools/sim_coast_chain.py` 或任何既有控制器、配置与基线结果。

## 2. 对照设计与视角隔离约束

- **相同初始快照与公平对照**：每个 `(variant, seed, reverse)` 仅构造一次 `setup_world(cfg)`，通过 `world.fork()` 派生两局并校验 `base_world.checksum()` 未被修改。两局共用同一 `DefenderPolicy` 与 `ChainReferee`。
- **同经济与同舰种**：`PluggableAttackerPolicy` 直接包装未改动的 `AttackerPolicy(coast, rules, "unblock")`，使村民采木/采金、主坞训练 `galley`、箭塔警戒以及东南角 2 艘 `fire_ship` 解封预备队完全一致；仅将作战 `galley` 舰队（初始 3 艘先锋 + 后续新造战舰）替换为独立可插拔的 `GuardedFleetController`。
- **严禁真值泄漏**：
  - `PublicSeaBrief` 仅包含 3 个公开航点：`channel_center`、`attacker_dock`、`harbor_mouth`（以及由此派生的中点集结点 `rally_point`），不含 `fort_pos`、`lure_rally`、防守方船坞、`reverse`、场景名或席位编号。
  - 岸防识别仅依赖 `View`：
    1. `view.visible` / `view.memory` 中 `owner not in view.allies` 且带占地与攻击力的陆地建筑；
    2. 迷雾岸火观测：因 `castle`（4×4 占地、`reach=8`、`sight=11`）射程超过 `galley` 视野（`sight=8`），当己方战舰在相邻观测间隔内掉血超过可见/上一拍可见非陆防敌军最大可解释伤害时，将受击位置记入 `fire_hazards`，停止深入追击并在公开安全集结点 `rally_point` 集结后再重返航道。
- **不以纯撤退判成功**：`active_hold_ok` 同时要求 `reengaged_active`（开局 30s 后仍在航道积极交战/保持至少 5s）、`can_relaunch`（新造船可驶离港区；若曾被封港则需解封后再出港）与 `accounting_ok`。`test_pure_retreat_is_not_marked_success` 显式验证全员撤回角落虽可令岸堡伤害为 `0`，但 `reengaged_active=False`、`active_hold_ok=False`。

## 3. 16 局配对矩阵结果（2 种子 × 双向镜像 × 有无岸堡 × 2 策略）

- **复现命令**：
  ```bash
  python3 -m tools.sim_fleet_control --seeds 41,53 --variants baseline,no_fort --mirror --compact
  ```
- **规则指纹 (`rules`)**：`f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4`
- **确定性摘要 (`runs_sha256`)**：`3f4afc8a3cc4fee52e9b024efcf028d4b2565552b959a96bcc8c4b9a722e6be8`（两次独立运行完全一致）
- **全局完整性**：`total_runs = 16`，`all_accounting_ok = True`（16/16），`rejected_orders_total = 0`，全部 8 组镜像对 `mirror_diffs = 0`。
- **未完成局统计 (`unfinished_runs`)**：`16/16` 均在 `limit_s = 250.0` 到时结束（`unfinished = True, timed_out = True`），原因系 `sim_coast_chain.setup_world` 使用 `victory="sandbox"` 模式，无提前胜负终局条件；工具与汇总表均如实记录。

### 3.1 分组均值汇总（每组 4 局 = 2 种子 × 正反向）

| 场景 : 策略 | 岸堡均值伤害 | 岸堡射程战损 | 先锋损 | 孤立连送 | 攻方总损 | 守方总损 | 攻方独控航道(s) | 守方独控航道(s) | 航道争夺(s) | 30s后活跃(s) | 触发岸防脱离 | 触发封港 | 均值出港船 | 可再出港 | 积极保持通过 | 拒单 | 到时未完 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline:blind_chase` | 275.0 | 3.0 | 3.0 | 2.0 | 4.0 | 5.0 | 5.125 | 174.0 | 1.0 | 0.0 | 0/4 | 4/4 | 4.0 | 4/4 | 0/4 | 0 | 4/4 |
| `baseline:guarded_regroup` | 35.0 | 0.0 | 2.5 | 0.0 | 3.0 | 6.0 | 139.25 | 20.75 | 84.875 | 196.5 | 4/4 | 2/4 | 5.0 | 4/4 | 4/4 | 0 | 4/4 |
| `no_fort:blind_chase` | 0.0 | 0.0 | 3.0 | 2.5 | 5.0 | 5.0 | 32.75 | 119.0 | 24.25 | 50.875 | 0/4 | 4/4 | 4.5 | 4/4 | 4/4 | 0 | 4/4 |
| `no_fort:guarded_regroup` | 0.0 | 0.0 | 2.5 | 0.0 | 3.0 | 6.0 | 214.375 | 0.0 | 15.5 | 220.25 | 0/4 | 0/4 | 5.0 | 4/4 | 4/4 | 0 | 4/4 |

### 3.2 单局明细（正反向镜像完全一致，每种子仅列 `reverse=0/1` 共有观测值）

| 场景 | 策略 | 种子 | 岸堡发射/伤害/射程损/暴露(s) | 先锋损/孤立损/攻损/守损/残存 | 岸防触发/集结轮次 | 航道攻控/守控/争夺/30s后(s) | 封港/封锁(s)/堵船(s)/造/出/解封出 | 积极保持 |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- |
| `baseline` | `blind_chase` | 41 | 50 / 270.0 / 3 / 19.25 | 3 / 2 / 4 / 5 / 6 | 0 / 0 | 5.00 / 174.00 / 1.00 / 0.00 | 是 / 40.75 / 17.75 / 5 / 4 / 4 | 否 |
| `baseline` | `guarded_regroup` | 41 | 15 / 35.0 / 0 / 5.50 | 3 / 0 / 4 / 6 / 6 | 1 / 1 | 128.50 / 41.50 / 71.75 / 172.75 | 是 / 28.25 / 3.00 / 5 / 5 / 3 | 是 |
| `baseline` | `blind_chase` | 53 | 50 / 280.0 / 3 / 19.25 | 3 / 2 / 4 / 5 / 6 | 0 / 0 | 5.25 / 174.00 / 1.00 / 0.00 | 是 / 41.75 / 19.00 / 5 / 4 / 4 | 否 |
| `baseline` | `guarded_regroup` | 53 | 15 / 35.0 / 0 / 5.50 | 2 / 0 / 2 / 6 / 8 | 1 / 1 | 150.00 / 0.00 / 98.00 / 220.25 | 否 / 0.00 / 0.00 / 5 / 5 / 0 | 是 |
| `no_fort` | `blind_chase` | 41 | 0 / 0.0 / 0 / 0.00 | 3 / 2 / 5 / 5 / 5 | 0 / 0 | 31.50 / 132.50 / 22.75 / 48.25 | 是 / 16.50 / 2.00 / 5 / 5 / 3 | 是 |
| `no_fort` | `guarded_regroup` | 41 | 0 / 0.0 / 0 / 0.00 | 2 / 0 / 3 / 6 / 7 | 0 / 0 | 217.25 / 0.00 / 12.50 / 220.25 | 否 / 0.00 / 0.00 / 5 / 5 / 0 | 是 |
| `no_fort` | `blind_chase` | 53 | 0 / 0.0 / 0 / 0.00 | 3 / 3 / 5 / 5 / 4 | 0 / 0 | 34.00 / 105.50 / 25.75 / 53.50 | 是 / 52.50 / 41.75 / 4 / 4 / 2 | 是 |
| `no_fort` | `guarded_regroup` | 53 | 0 / 0.0 / 0 / 0.00 | 3 / 0 / 3 / 6 / 7 | 0 / 0 | 211.50 / 0.00 / 18.50 / 220.25 | 否 / 0.00 / 0.00 / 5 / 5 / 0 | 是 |

## 4. 关键对照观察

1. **有岸堡 (`baseline`)**：
   - `blind_chase` 3 艘先锋全部追进岸堡射程阵亡（`mean_fort_damage = 275.0`、`mean_fort_losses = 3`），后续新船分批送出导致 `mean_isolated_losses = 2`，30s 后航道活跃为 `0.0s`，4/4 局均被长期封港（封锁 40.75–41.75s，完工船阻塞 17.75–19.00s），`active_hold_ok = 0/4`。
   - `guarded_regroup` 仅承受首次迷雾岸火试探（15 箭、`35.0` 伤害、5.50s 暴露、`0` 射程战损）即触发脱离并在安全点集结（4/4 局 `shore_guard_events = 1, regroup_cycles = 1`），`isolated_losses` 降至 `0`，攻方独控航道由 `5.125s` 升至 `139.25s`，守方独控由 `174.0s` 降至 `20.75s`。
   - 种子间存在真实差异：种子 53 全程阻断封港（`blockade = False`）；种子 41 在中段仍短暂被封港 `28.25s`（阻塞 `3.0s`），随后与解封机制协同清港并完成 `5/5` 新船出港（`post_release_exited = 3`），`active_hold_ok = 4/4`。
2. **无岸堡负例 (`no_fort`)**：
   - `guarded_regroup` 在全部 4 局中均未误触发岸防撤退（`shore_guard_triggered_runs = 0/4`、`regroup_cycles = 0/4`），验证岸防识别不依赖预设坐标或时间表。
   - 即使无岸堡，`blind_chase` 仍因先锋深追至守方护航点及新船单艘续送出现 `mean_isolated_losses = 2.5` 与 `4/4` 封港；`guarded_regroup` 靠新船成组集结将 `isolated_losses` 压至 `0`、`blockade_runs` 降至 `0/4`，攻方独控航道由 `32.75s` 升至 `214.375s`。

## 5. 已知局限与后续建议复测

- **迷雾岸火归因边界**：迷雾岸火检测通过“己方单船掉血 > 可见敌舰最大可解释伤害”推断未知岸防。若未来扩展至有超视野敌舰（如 `cannon_galleon` 在 8 格视野外炮击战舰）主动攻击战舰的场景，可能触发同类安全撤离标记；本基准防守方仅用 `cannon_galleon` 轰击岸上建筑，因此未出现误判。
- **沙盒到时统计**：受基准世界 `victory="sandbox"` 约束，所有局均在 `250s` 到时结束（`unfinished = True`），不代表分出终局胜负。
- **种子 41 短暂封港**：在保持与基线同经济、同 `fire_ship` 预备队规则的前提下，种子 41 `baseline` 仍出现 28.25s 封港与 3.0s 阻塞（较基线 40.75s / 17.75s 缩短，但未完全消除）。
- **建议复测命令**：
  ```bash
  python3 -m unittest -v tests/test_sim_fleet_control.py
  python3 -m tools.sim_fleet_control --seeds 41,53 --variants baseline,no_fort --mirror --compact
  ```
